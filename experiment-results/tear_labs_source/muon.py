"""Single-GPU Muon optimizer (Newton-Schulz orthogonalized momentum updates).

Matches the modded-nanoGPT Muon recipe:
  - 5-step quintic Newton-Schulz iteration in bfloat16
  - Nesterov momentum (default 0.95)
  - Rectangular aspect-ratio scaling: max(1, rows / cols) ** 0.5
  - Optional decoupled weight decay
"""

from __future__ import annotations

import torch


def _zeropower_via_newtonschulz5_eager(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz iteration approximating the nearest semi-orthogonal matrix."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


_zeropower_compiled = None


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    global _zeropower_compiled
    if G.is_cuda:
        if _zeropower_compiled is None:
            _zeropower_compiled = torch.compile(_zeropower_via_newtonschulz5_eager)
        return _zeropower_compiled(G, steps=steps)
    return _zeropower_via_newtonschulz5_eager(G, steps=steps)


class Muon(torch.optim.Optimizer):
    """Muon - MomentUm Orthogonalized by Newton-schulz for 2D hidden weight matrices."""

    def __init__(
        self,
        params,
        lr: float = 0.05,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                if g.ndim != 2:
                    raise ValueError(f"Muon only supports 2D matrices, got shape {tuple(p.shape)}")

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1.0 - momentum)
                update_g = g.lerp(buf, momentum) if nesterov else buf

                orth = zeropower_via_newtonschulz5(update_g, steps=ns_steps)
                scale = max(1.0, p.size(0) / float(p.size(1))) ** 0.5
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth.to(p.dtype), alpha=-lr * scale)

        return loss
