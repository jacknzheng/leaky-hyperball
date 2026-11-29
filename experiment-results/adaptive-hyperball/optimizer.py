"""Local one-step radius/LR adaptation on top of the existing Muon direction.

The direction, incoming weights and controller decisions are held fixed when
differentiating the preceding update. This is not differentiation through training.
"""
import math

import torch
import torch.distributed as dist


def muon_direction(grad, momentum, mu=0.95):
    # Same arithmetic, BF16 Newton-Schulz and 12 iterations as the source baseline.
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu)  # deliberately overwrites the input gradient
    x = update.bfloat16()
    transpose = grad.size(-2) > grad.size(-1)
    if transpose:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(12):
        a = x @ x.mT
        b = -1.5 * a + 0.5 * a @ a
        x = 2 * x + b @ x
    if transpose:
        x = x.mT
    x *= max(1, grad.size(-2) / grad.size(-1)) ** 0.5
    return x


def normalized_step(u, direction, eta, radius):
    """Return the new weight and exact partial derivative w.r.t. log(eta).

    u and direction have unit Frobenius norm (a zero direction is also valid).
    radius is the output radius, independent of eta in this local derivative.
    eta < 1 ensures the normalization denominator cannot vanish.
    """
    v = u - eta * direction
    v_norm = v.norm()
    q = v / v_norm
    weight = radius * q
    jacobian = -(radius * eta / v_norm) * (direction - q * (q * direction).sum())
    return weight, jacobian


class AdaptiveHyperball(torch.optim.Optimizer):
    def __init__(self, named_params, *, arm, lr=0.018, mu=0.95,
                 radius_rate=0.1, lr_rate=1.0, grad_divisor=1.0,
                 max_log_change=0.02, lr_min=1e-5, lr_max=0.1,
                 radius_min_ratio=0.1, radius_max_ratio=10.0,
                 compile_direction=False):
        if arm not in ("radius", "lr", "both"):
            raise ValueError("Only radius, lr and both are supported; no baseline run.")
        if not (0 < lr_min <= lr <= lr_max < 1 and 0 <= mu < 1):
            raise ValueError("Require 0 < lr_min <= lr <= lr_max < 1 and 0 <= mu < 1")
        values = (radius_rate, lr_rate, grad_divisor, max_log_change,
                  radius_min_ratio, radius_max_ratio)
        if not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError("Controller rates, divisor, limits must be finite and positive")
        if not radius_min_ratio <= 1 <= radius_max_ratio:
            raise ValueError("Radius bounds must contain the initial radius")
        named_params = sorted(list(named_params), key=lambda item: item[1].size(), reverse=True)
        if not named_params:
            raise ValueError("At least one matrix is required")
        for name, p in named_params:
            if p.ndim != 2 or p.dtype not in (torch.float32, torch.float64):
                raise ValueError(f"{name}: use FP32 or FP64 matrix master weights")
            if not torch.isfinite(p).all() or p.norm() <= 0:
                raise ValueError(f"{name}: weights must be finite with nonzero norm")
        defaults = dict(lr=lr, mu=mu, arm=arm, radius_rate=radius_rate,
                        lr_rate=lr_rate, grad_divisor=grad_divisor,
                        max_log_change=max_log_change, lr_min=lr_min, lr_max=lr_max,
                        radius_min_ratio=radius_min_ratio, radius_max_ratio=radius_max_ratio)
        super().__init__([dict(params=[p for _, p in named_params],
                               param_names=[n for n, _ in named_params])], defaults)
        self.direction_fn = torch.compile(muon_direction) if compile_direction else muon_direction

    @torch.no_grad()
    def step(self):
        distributed = dist.is_initialized()
        rank = dist.get_rank() if distributed else 0
        world = dist.get_world_size() if distributed else 1
        group = self.param_groups[0]
        params = group["params"]
        # Every rank participates in failure checks before parameter broadcasts.
        bad = torch.zeros((), device=params[0].device, dtype=torch.int32)
        for p in params:
            if p.grad is None:
                bad.fill_(1)
            else:
                bad.copy_(torch.maximum(bad, (~torch.isfinite(p.grad).all()).int()))
            bad.copy_(torch.maximum(bad, (~torch.isfinite(p).all()).int()))
        if distributed:
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        if bad.item():
            raise FloatingPointError("Missing/nonfinite gradient or nonfinite weights before step")

        records = []
        for index, (name, p) in enumerate(zip(group["param_names"], params)):
            if index % world != rank:
                continue
            state = self.state[p]
            if not state:
                initial_radius = p.norm()
                state.update(momentum=torch.zeros_like(p), initial_radius=initial_radius,
                             log_radius=initial_radius.log(), log_lr=p.new_tensor(group["lr"]).log(),
                             previous_jacobian=torch.zeros_like(p), step=0)
            g = p.grad
            radius_before = p.norm()
            u = p / radius_before
            gradient_norm = g.norm()
            # Read the unmodified, globally summed gradient BEFORE Muon mutates it.
            h_radius = (g * p).sum() / group["grad_divisor"]
            h_lr = (g * state["previous_jacobian"]).sum() / group["grad_divisor"]
            alignment = -(g * state["previous_jacobian"]).sum() / (
                gradient_norm * state["previous_jacobian"].norm()).clamp_min(1e-30)
            weight_gradient_cos = (g * u).sum() / gradient_norm.clamp_min(1e-30)

            old_log_radius = state["log_radius"].clone()
            old_log_lr = state["log_lr"].clone()
            radius_raw_delta = -group["radius_rate"] * h_radius
            lr_raw_delta = -group["lr_rate"] * h_lr
            if group["arm"] in ("radius", "both"):
                state["log_radius"].add_(radius_raw_delta.clamp(-group["max_log_change"], group["max_log_change"]))
                state["log_radius"].clamp_(
                    state["initial_radius"].log() + math.log(group["radius_min_ratio"]),
                    state["initial_radius"].log() + math.log(group["radius_max_ratio"]))
            if group["arm"] in ("lr", "both"):
                state["log_lr"].add_(lr_raw_delta.clamp(-group["max_log_change"], group["max_log_change"]))
                state["log_lr"].clamp_(math.log(group["lr_min"]), math.log(group["lr_max"]))
                eta = state["log_lr"].exp()
            else:
                eta = p.new_tensor(group["lr"])  # scheduled LR in the radius-only arm
            target_radius = state["log_radius"].exp()
            direction = self.direction_fn(g, state["momentum"], group["mu"]).to(p.dtype)
            direction_norm = direction.norm()
            direction = direction / direction_norm.clamp_min(1e-30)
            new_weight, jacobian = normalized_step(u, direction, eta, target_radius)
            q = new_weight / target_radius
            # Stable even for tiny angles; unlike chord length this is in radians.
            angle = 2 * torch.atan2((q - u).norm(), (q + u).norm())
            p.copy_(new_weight)
            state["previous_jacobian"].copy_(jacobian)
            finite = torch.isfinite(p).all() & torch.isfinite(jacobian).all()
            finite &= torch.isfinite(h_radius) & torch.isfinite(h_lr)
            bad.copy_(torch.maximum(bad, (~finite).int()))
            values = dict(radius_before=radius_before, radius=target_radius,
                          radius_ratio=target_radius / state["initial_radius"], lr=eta,
                          angle_radians=angle, chord=(q - u).norm(),
                          weight_update_cos=(u * direction).sum(), weight_gradient_cos=weight_gradient_cos,
                          lag_one_alignment=alignment, hypergrad_log_radius=h_radius,
                          hypergrad_log_lr=h_lr, mean_gradient_norm=gradient_norm / group["grad_divisor"],
                          delta_log_radius=state["log_radius"] - old_log_radius,
                          delta_log_lr=state["log_lr"] - old_log_lr,
                          normalization_denominator=(u - eta * direction).norm(),
                          radius_relative_error=(p.norm() / target_radius - 1).abs(),
                          lr_step_clipped=(lr_raw_delta.abs() > group["max_log_change"]).to(p.dtype),
                          radius_step_clipped=(radius_raw_delta.abs() > group["max_log_change"]).to(p.dtype),
                          lr_at_bound=((eta <= group["lr_min"] * 1.00001) | (eta >= group["lr_max"] * 0.99999)).to(p.dtype),
                          radius_at_bound=((target_radius <= state["initial_radius"] * group["radius_min_ratio"] * 1.00001) |
                                           (target_radius >= state["initial_radius"] * group["radius_max_ratio"] * 0.99999)).to(p.dtype))
            row = dict(zip(values, torch.stack(list(values.values())).cpu().tolist()))
            row.update(matrix=name, step=state["step"] + 1, finite=bool(finite),
                       lag_one_valid=state["step"] > 0,
                       radius_active=group["arm"] in ("radius", "both"),
                       lr_active=group["arm"] in ("lr", "both"))
            if state["step"] == 0:
                row["lag_one_alignment"] = None
                row["hypergrad_log_lr"] = None
            records.append(row)
            state["step"] += 1
        if distributed:
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        if bad.item():
            raise FloatingPointError("Nonfinite update/controller; run stopped")
        if distributed:
            # Owners retain matrix momentum/Jacobians; all ranks receive identical weights.
            # Sequential broadcasts prioritize transparent correctness over speedrun timing.
            for index, p in enumerate(params):
                dist.broadcast(p, src=index % world)
        return records
