"""
train_soaph_pr302.py

Exact surgical swap on modded-nanogpt Track 3 Record #27 / PR #302 (20260518_soaph,
train_gpt_simple_soaph.py), preserving architecture, initialization, seed, AdamW aux
groups, constant momentum (0.95), Hyperball scale-invariant update, and LR schedule
(lr=0.018, lr_steps=3200, lr_power=1.25, lr_floor=0.0, train_steps=3125) verbatim,
while swapping ONLY the SOAP basis + trace-scaled denominator update rule:

    M_t = beta_f M_{t-1} + (1 - beta_f) G_t
    H_t = beta_s H_{t-1} + (1 - beta_s) G_t
    L_t = beta_L L_{t-1} + (1 - beta_L) H_t H_t^T
    R_t = beta_R R_{t-1} + (1 - beta_R) H_t^T H_t
    U_t, V_t = QR-tracked eigenbasis of (L_t, R_t)
    G_tilde_t = U_t^T G_t V_t
    S_t = beta_2 S_{t-1} + (1 - beta_2) G_tilde_t^2
    D_t = U_t ((U_t^T M_t V_t) / sqrt(S_t + v_gamma * mean(S_t) + eps^2)) V_t^T

Setting --beta-s 0.0 --beta-l 0.90 --beta-r 0.90 --beta2 0.90 --v-gamma 0.0 --denom-mode pr302
recovers PR #302 verbatim.

Includes the zero-perturbation 33-metric diagnostic suite (diagnostics.py).
"""

import os
import sys
import argparse
import gzip
import json
import math
import time
from pathlib import Path

code = Path(__file__).read_text()

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnostics as diag_mod


EARLY_DIAG_STEPS = {2, 5, 10, 25, 50, 75, 100}


########################################
#              Dataloader              #
########################################

def _load_data_shard(file: Path):
    header = torch.from_file(str(file), False, 256, dtype=torch.int32)
    assert header[0] == 20240520, "magic number mismatch in the data .bin file"
    assert header[1] == 1, "unsupported version"
    num_tokens = int(header[2])
    with file.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=True)
        f.seek(256 * 4)
        nbytes = f.readinto(tokens.numpy())
        assert nbytes == 2 * num_tokens, "number of tokens read does not match header"
    return tokens


def distributed_data_generator(filename_pattern: str, batch_size: int, seq_len=1024):
    files = sorted(Path.cwd().glob(filename_pattern))
    assert len(files) > 0, f"No files matched {filename_pattern} in {Path.cwd()}"
    assert batch_size % dist.get_world_size() == 0
    local_batch_size = batch_size // dist.get_world_size()
    file_iter = iter(files)
    tokens, pos = _load_data_shard(next(file_iter)), 0
    while True:
        if pos + batch_size + 1 >= len(tokens):
            tokens, pos = _load_data_shard(next(file_iter)), 0
        buf = tokens[pos + dist.get_rank() * local_batch_size:][:local_batch_size + 1]
        inputs = buf[:-1].to(device="cuda", dtype=torch.int32, non_blocking=True)
        targets = buf[1:].to(device="cuda", dtype=torch.int64, non_blocking=True)
        pos += batch_size
        yield inputs.view(-1, seq_len), targets.view(-1, seq_len)


########################################
#     Probe Activation Cov Capture     #
########################################

collect_probe_act = False


@torch.no_grad()
def _accumulate_probe_act_cov(weights: list[Tensor], x: Tensor):
    xf = x.detach().flatten(0, -2).float()
    local_gram = xf.T @ xf
    local_n = xf.size(0)
    for w in weights:
        if not hasattr(w, "_probe_act_gram"):
            w._probe_act_gram = local_gram.clone()
            w._probe_act_count = local_n
        else:
            w._probe_act_gram.add_(local_gram)
            w._probe_act_count += local_n


def collect_probe_signals(
    model: nn.Module,
    soap_params: list[Tensor],
    probe_inputs: Tensor,
    probe_targets: Tensor,
    mbs: int,
    train_batch_size: int,
):
    """Zero-perturbation probe pass on independent held-out tokens at current weights W_t."""
    global collect_probe_act
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0

    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state() if torch.cuda.is_available() and probe_inputs.is_cuda else None

    saved_grads = {p: p.grad for p in model.parameters()}
    for p in model.parameters():
        p.grad = None

    num_seqs = probe_inputs.size(0)
    seq_len = probe_inputs.size(1)
    probe_mbs = min(mbs, 8)
    n_chunks = max(1, (num_seqs + probe_mbs - 1) // probe_mbs)
    total_probe_tokens = num_seqs * seq_len * world_size

    collect_probe_act = True
    try:
        for i in range(n_chunks):
            s = i * probe_mbs
            e = min((i + 1) * probe_mbs, num_seqs)
            loss = model.forward(probe_inputs[s:e], probe_targets[s:e])
            loss.backward()
    finally:
        collect_probe_act = False

    grad_scale = float(train_batch_size) / max(float(total_probe_tokens), 1.0)
    for p in soap_params:
        owner = getattr(p, "owner", 0)
        pg = p.grad
        if pg is not None:
            pg_f = pg.detach().float()
            if world_size > 1:
                dist.reduce(pg_f, dst=owner, op=dist.ReduceOp.SUM)
            if rank == owner:
                p._indep_grad = pg_f * grad_scale

        if hasattr(p, "_probe_act_gram"):
            gram = p._probe_act_gram
            cnt = p._probe_act_count
            del p._probe_act_gram
            del p._probe_act_count
            if world_size > 1:
                dist.reduce(gram, dst=owner, op=dist.ReduceOp.SUM)
            if rank == owner:
                p._probe_act_cov = gram / max(float(cnt * world_size), 1.0)

    for p, g in saved_grads.items():
        p.grad = g

    torch.set_rng_state(cpu_rng)
    if cuda_rng is not None:
        torch.cuda.set_rng_state(cuda_rng)


########################################
#      Architecture (PR #302 verbatim) #
########################################

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), weight=self.gains.type_as(x))


class Linear(nn.Linear):
    def __init__(self, in_features, out_features, collect_self=True):
        super().__init__(in_features, out_features, bias=True)
        self.collect_self = collect_self

    def forward(self, x):
        if collect_probe_act and self.collect_self and hasattr(self.weight, "owner"):
            _accumulate_probe_act_cov([self.weight], x)
        return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))


class Rotary(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim // 4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim // 4)]))

    def forward(self, x_BTHD: Tensor):
        pos = torch.arange(x_BTHD.size(1), dtype=torch.float32, device=x_BTHD.device)
        theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
        cos, sin = theta.cos(), theta.sin()
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim=128):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim, collect_self=False)
        self.k = Linear(dim, hdim, collect_self=False)
        self.v = Linear(dim, hdim, collect_self=False)
        self.proj = Linear(hdim, dim, collect_self=True)
        self.rotary = Rotary(head_dim)

    def forward(self, x: Tensor):
        if collect_probe_act and hasattr(self.q.weight, "owner"):
            _accumulate_probe_act_cov([self.q.weight, self.k.weight, self.v.weight], x)
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            scale=0.12, is_causal=True,
        ).transpose(1, 2)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hdim = 4 * dim
        self.fc = Linear(dim, hdim, collect_self=True)
        self.proj = Linear(hdim, dim, collect_self=True)

    def forward(self, x: Tensor):
        x = self.fc(x)
        x = x.relu().square()
        x = self.proj(x)
        return x


class Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = CausalSelfAttention(dim)
        self.mlp = MLP(dim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, model_dim).bfloat16()
        self.blocks = nn.ModuleList([Block(model_dim) for _ in range(num_layers)])
        self.proj = Linear(model_dim, vocab_size, collect_self=False)
        self.norm1 = RMSNorm(model_dim)
        self.norm2 = RMSNorm(model_dim)

    def forward(self, inputs: Tensor, targets: Tensor):
        x = self.norm1(self.embed(inputs))
        for block in self.blocks:
            x = block(x)
        logits = self.proj(self.norm2(x)).float()
        logits = 15 * logits * (logits.square() + 15 ** 2).rsqrt()
        return F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")


########################################
#              Optimizer               #
########################################

@torch.no_grad()
def scale_invariant_update_(param: Tensor, update: Tensor, lr: float, eps: float = 1e-10):
    p_norm = param.norm()
    u_norm = update.norm()
    new_param = param - lr * update * p_norm / torch.clamp(u_norm, min=eps)
    param.copy_(new_param / torch.clamp(new_param.norm(), min=eps) * p_norm)


def _symmetrize(matrix: Tensor) -> Tensor:
    return 0.5 * (matrix + matrix.T)


def _initial_orthogonal_matrix(matrix: Tensor) -> Tensor:
    matrix = _symmetrize(matrix.float())
    eye = torch.eye(matrix.shape[0], device=matrix.device, dtype=torch.float32)
    try:
        _, q = torch.linalg.eigh(matrix + 1e-30 * eye)
    except RuntimeError:
        _, q = torch.linalg.eigh((matrix + 1e-30 * eye).double())
        q = q.float()
    return torch.flip(q, dims=[1]).contiguous()


def _soap_update_impl(
    grad: Tensor,
    momentum_buffer: Tensor,
    basis_ema_buffer: Tensor,
    square_buffer: Tensor,
    left_buffer: Tensor,
    right_buffer: Tensor,
    Q_left: Tensor,
    Q_right: Tensor,
    momentum: float,
    beta_s: float,
    beta_l: float,
    beta_r: float,
    beta2: float,
    v_gamma: float,
    eps: float,
    use_boxed_denom: bool,
) -> Tensor:
    # Fast momentum EMA: M_t = beta_f M_{t-1} + (1 - beta_f) G_t
    momentum_buffer.lerp_(grad, 1.0 - momentum)
    M = momentum_buffer

    # Slow / denoised gradient EMA for Kronecker basis: H_t = beta_s H_{t-1} + (1 - beta_s) G_t
    if beta_s > 0.0:
        basis_ema_buffer.lerp_(grad, 1.0 - beta_s)
        H = basis_ema_buffer
    else:
        H = grad

    # Kronecker second moments: L_t, R_t
    left_buffer.mul_(beta_l).addmm_(H, H.T, beta=1.0, alpha=1.0 - beta_l)
    right_buffer.mul_(beta_r).addmm_(H.T, H, beta=1.0, alpha=1.0 - beta_r)

    # Project into current SOAP basis
    M_eigen = Q_left.T @ M @ Q_right
    G_eigen = Q_left.T @ grad @ Q_right

    # Rotated diagonal second moment: S_t = beta_2 S_{t-1} + (1 - beta_2) G_tilde_t^2
    square_buffer.mul_(beta2).addcmul_(G_eigen, G_eigen, value=1.0 - beta2)

    # Precondition in SOAP basis and rotate back
    if use_boxed_denom:
        ridge = v_gamma * square_buffer.mean() + eps * eps
        denom = (square_buffer + ridge).sqrt()
    else:
        denom = square_buffer.sqrt().add(eps)
    U_eigen = M_eigen / denom
    U = Q_left @ U_eigen @ Q_right.T
    return U


soap_update_compiled = torch.compile(_soap_update_impl)


class SOAPH(torch.optim.Optimizer):
    def __init__(
        self,
        named_params,
        lr: float = 0.018,
        momentum: float = 0.95,
        beta_s: float = 0.90,
        beta_l: float = 0.95,
        beta_r: float = 0.95,
        beta2: float = 0.90,
        v_gamma: float = 0.01,
        denom_mode: str = "boxed",
        q_freq: int = 1,
        eps: float = 1e-8,
        hyperball_eps: float = 1e-10,
        compile_step: bool = True,
    ):
        assert isinstance(named_params, list) and len(named_params) >= 1
        assert denom_mode in ("boxed", "pr302")
        assert 0.0 <= beta_s < 1.0
        assert 0.0 <= beta_l < 1.0
        assert 0.0 <= beta_r < 1.0
        assert 0.0 <= beta2 < 1.0

        self.param_names = {p: n for n, p in named_params}
        params = [p for _, p in named_params]
        for p in params:
            assert p.ndim == 2, f"SOAPH expects only 2D parameters, got shape {tuple(p.shape)}"

        params = sorted(params, key=lambda x: x.numel(), reverse=True)

        defaults = dict(
            lr=lr,
            momentum=momentum,
            beta_s=beta_s,
            beta_l=beta_l,
            beta_r=beta_r,
            beta2=beta2,
            v_gamma=v_gamma,
            use_boxed_denom=(denom_mode == "boxed"),
            q_freq=q_freq,
            eps=eps,
            hyperball_eps=hyperball_eps,
        )
        self.compile_step = compile_step
        self.collect_diag = False
        self.last_matrix_diagnostics = []
        super().__init__(params, defaults)

    @torch.no_grad()
    def _init_state(self, p: Tensor, state: dict) -> None:
        m, n = p.shape
        state["step"] = 0
        state["momentum_buffer"] = torch.zeros_like(p)
        state["basis_ema_buffer"] = torch.zeros_like(p)
        state["square_buffer"] = torch.zeros_like(p)
        state["left_buffer"] = torch.zeros((m, m), dtype=p.dtype, device=p.device)
        state["right_buffer"] = torch.zeros((n, n), dtype=p.dtype, device=p.device)
        state["Q_left"] = _initial_orthogonal_matrix(p.grad @ p.grad.T)
        state["Q_right"] = _initial_orthogonal_matrix(p.grad.T @ p.grad)

    @torch.no_grad()
    def _refresh_q(self, state: dict, collect_diag: bool = False):
        L = state["left_buffer"]
        R = state["right_buffer"]
        Q_left_old = state["Q_left"]
        Q_right_old = state["Q_right"]

        Q_left, _ = torch.linalg.qr(L.float() @ Q_left_old.float(), mode="reduced")
        Q_right, _ = torch.linalg.qr(R.float() @ Q_right_old.float(), mode="reduced")

        qr_diag = None
        if collect_diag:
            qr_diag = dict(
                row_change=diag_mod.compute_basis_change_metrics(Q_left_old, Q_left),
                col_change=diag_mod.compute_basis_change_metrics(Q_right_old, Q_right),
                second_moment_inconsistency=diag_mod.compute_second_moment_inconsistency(
                    Q_left_old, Q_right_old, Q_left, Q_right, state["square_buffer"]
                ),
            )

        state["Q_left"].copy_(Q_left.to(dtype=Q_left_old.dtype))
        state["Q_right"].copy_(Q_right.to(dtype=Q_right_old.dtype))
        return qr_diag

    @torch.no_grad()
    def _step_param(self, p: Tensor, group: dict) -> None:
        if p.grad is None:
            return
        if p.grad.is_sparse:
            raise RuntimeError("SOAPH does not support sparse gradients")

        grad = p.grad
        state = self.state[p]
        if len(state) == 0:
            self._init_state(p, state)

        lr = group["lr"]
        momentum = group["momentum"]
        beta_s = group["beta_s"]
        beta_l = group["beta_l"]
        beta_r = group["beta_r"]
        beta2 = group["beta2"]
        v_gamma = group["v_gamma"]
        use_boxed_denom = group["use_boxed_denom"]
        q_freq = group["q_freq"]
        eps = group["eps"]
        hyperball_eps = group["hyperball_eps"]

        state["step"] += 1
        step = state["step"]

        if not self.collect_diag:
            fn = soap_update_compiled if self.compile_step else _soap_update_impl
            update = fn(
                grad=grad,
                momentum_buffer=state["momentum_buffer"],
                basis_ema_buffer=state["basis_ema_buffer"],
                square_buffer=state["square_buffer"],
                left_buffer=state["left_buffer"],
                right_buffer=state["right_buffer"],
                Q_left=state["Q_left"],
                Q_right=state["Q_right"],
                momentum=momentum,
                beta_s=beta_s,
                beta_l=beta_l,
                beta_r=beta_r,
                beta2=beta2,
                v_gamma=v_gamma,
                eps=eps,
                use_boxed_denom=use_boxed_denom,
            )
            if step % q_freq == 0:
                self._refresh_q(state, collect_diag=False)
            scale_invariant_update_(param=p, update=update, lr=lr, eps=hyperball_eps)
            return

        # Diagnostic step (identical kernels to fast path for bit-for-bit zero perturbation)
        w_before = p.detach().float().clone()
        left_prev = state["left_buffer"].detach().float().clone()
        right_prev = state["right_buffer"].detach().float().clone()

        state["momentum_buffer"].lerp_(grad, 1.0 - momentum)
        M = state["momentum_buffer"]

        if beta_s > 0.0:
            state["basis_ema_buffer"].lerp_(grad, 1.0 - beta_s)
            H = state["basis_ema_buffer"]
        else:
            H = grad

        state["left_buffer"].mul_(beta_l).addmm_(H, H.T, beta=1.0, alpha=1.0 - beta_l)
        state["right_buffer"].mul_(beta_r).addmm_(H.T, H, beta=1.0, alpha=1.0 - beta_r)

        left_prev_norm = float(left_prev.norm().item())
        right_prev_norm = float(right_prev.norm().item())
        row_gram_pert = (
            float((state["left_buffer"].float() - left_prev).norm().item() / left_prev_norm)
            if left_prev_norm > 1e-30
            else None
        )
        col_gram_pert = (
            float((state["right_buffer"].float() - right_prev).norm().item() / right_prev_norm)
            if right_prev_norm > 1e-30
            else None
        )

        Q_left = state["Q_left"]
        Q_right = state["Q_right"]
        M_eigen = Q_left.T @ M @ Q_right
        G_eigen = Q_left.T @ grad @ Q_right
        state["square_buffer"].mul_(beta2).addcmul_(G_eigen, G_eigen, value=1.0 - beta2)

        if use_boxed_denom:
            ridge = v_gamma * state["square_buffer"].mean() + eps * eps
            denom = (state["square_buffer"] + ridge).sqrt()
        else:
            denom = state["square_buffer"].sqrt().add(eps)

        noise_diag = diag_mod.compute_noise_suppression_metrics(
            projected_m=M_eigen,
            s_t=state["square_buffer"],
            denom=denom,
            v_gamma=(v_gamma if use_boxed_denom else 0.0),
            eps=eps,
        )

        U_eigen = M_eigen / denom
        update = Q_left @ U_eigen @ Q_right.T

        qr_diag = None
        if step % q_freq == 0:
            qr_diag = self._refresh_q(state, collect_diag=True)

        scale_invariant_update_(param=p, update=update, lr=lr, eps=hyperball_eps)
        delta_w = p.detach().float() - w_before

        if qr_diag is None:
            empty_change = diag_mod.compute_basis_change_metrics(None, state["Q_left"])
            qr_diag = dict(
                row_change=empty_change,
                col_change=empty_change,
                second_moment_inconsistency=None,
            )
        basis_diag = dict(
            row_change=qr_diag["row_change"],
            col_change=qr_diag["col_change"],
            second_moment_inconsistency=qr_diag["second_moment_inconsistency"],
            row_gram_perturbation=row_gram_pert,
            col_gram_perturbation=col_gram_pert,
        )

        indep_grad = getattr(p, "_indep_grad", None)
        probe_act_cov = getattr(p, "_probe_act_cov", None)
        if hasattr(p, "_indep_grad"):
            del p._indep_grad
        if hasattr(p, "_probe_act_cov"):
            del p._probe_act_cov

        soap_raw_cos = diag_mod._safe_cosine(M, update)
        rec = diag_mod.compute_matrix_diagnostics(
            name=self.param_names[p],
            step=step,
            lr=lr,
            w_before=w_before,
            delta_w=delta_w,
            grad=grad,
            fast_m=M,
            slow_h=H,
            soap_d=update,
            q_row=state["Q_left"],
            q_col=state["Q_right"],
            row_gg=state["left_buffer"],
            col_gg=state["right_buffer"],
            basis_diag=basis_diag,
            noise_diag=noise_diag,
            indep_grad=indep_grad,
            probe_act_cov=probe_act_cov,
            trust_gate_val=None,
            soap_raw_cosine=soap_raw_cos,
        )
        self.last_matrix_diagnostics.append(rec)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self.last_matrix_diagnostics = []
        distributed = dist.is_available() and dist.is_initialized()
        if distributed:
            world_size = dist.get_world_size()
            rank = dist.get_rank()
        else:
            world_size = 1
            rank = 0

        for group in self.param_groups:
            params = group["params"]
            for i, p in enumerate(params):
                owner = i % world_size
                if rank == owner:
                    self._step_param(p, group)
                if distributed:
                    dist.broadcast(p, src=owner)

        return loss


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1, help="PR #302 default seed is 1")
    parser.add_argument("--beta-s", type=float, default=0.90, help="Slow EMA decay for H_t (0.0 = PR #302 raw G_t)")
    parser.add_argument("--beta-l", type=float, default=0.95, help="Left Gram EMA decay beta_L (PR #302 = 0.90)")
    parser.add_argument("--beta-r", type=float, default=0.95, help="Right Gram EMA decay beta_R (PR #302 = 0.90)")
    parser.add_argument("--beta2", type=float, default=0.90, help="Second-moment EMA decay beta_2 (PR #302 = 0.90)")
    parser.add_argument("--v-gamma", type=float, default=0.01, help="Trace-scaled damping gamma on S_t (0.0 = none)")
    parser.add_argument("--denom-mode", choices=["boxed", "pr302"], default="boxed")
    parser.add_argument("--diag-interval", type=int, default=125, help="Full 33-metric diagnostic cadence (0 disables)")
    parser.add_argument("--probe-seqs-per-rank", type=int, default=64)
    parser.add_argument("--stop-step", type=int, default=3125)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--run-id", type=str, required=True)
    return parser.parse_args()


def main():
    args = parse_args()

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    dist.barrier()
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    assert 8 % world_size == 0

    out = Path(args.out_dir)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=False)
        logfile = out / "trainer.log"
        print(f"Logging to {logfile}", flush=True)
    dist.barrier()

    def print0(s, console=False, log=True):
        if rank == 0:
            if console:
                print(s, flush=True)
            if log:
                with open(logfile, "a") as f:
                    print(s, file=f)

    print0(code)
    print0("=" * 100)
    print0(
        f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda} "
        f"on {torch.cuda.get_device_name(device)} with world_size {world_size}"
    )
    print0(f"Args: {vars(args)}")
    print0("=" * 100)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    print0(f"Using seed={args.seed}", console=True)

    val_tokens = 20 * 524288
    batch_size = 8 * 64 * 1024
    mbs = 64
    val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))
    probe_n = min(args.probe_seqs_per_rank, val_inputs.size(0))
    probe_inputs = val_inputs[:probe_n]
    probe_targets = val_targets[:probe_n]

    model = GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()
    model.compile(dynamic=False)

    # Exact PR #302 schedule constants (verbatim)
    train_steps = 3125
    lr_steps = 3200
    lr = 0.018
    lr_power = 1.25
    lr_floor = 0.0
    stop_step = min(args.stop_step, train_steps)

    # Exact PR #302 model initialization (verbatim)
    for module in model.modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()
    for name, p in model.named_parameters():
        if name.endswith("gains"):
            p.data.fill_(1)
        elif name.endswith(".attn.proj.weight"):
            p.data.mul_(1.25)
        elif name.endswith(".mlp.proj.weight"):
            p.data.mul_(3.0)
        elif name.endswith(".mlp.fc.weight"):
            p.data.mul_(1.5)
        elif name == "proj.weight":
            p.data.zero_()
        elif "proj" in name:
            p.data.zero_()

    # Exact PR #302 optimizer parameter splits
    named_block_params = [
        (n, p) for n, p in model.named_parameters()
        if n.startswith("blocks.") and p.ndim >= 2
    ]
    qkv_named = [
        (n, p) for n, p in named_block_params
        if n.endswith(".attn.q.weight") or n.endswith(".attn.k.weight") or n.endswith(".attn.v.weight")
    ]
    mlp_fc_named = [(n, p) for n, p in named_block_params if n.endswith(".mlp.fc.weight")]
    attn_proj_named = [(n, p) for n, p in named_block_params if n.endswith(".attn.proj.weight")]
    mlp_proj_named = [(n, p) for n, p in named_block_params if n.endswith(".mlp.proj.weight")]

    optimizer1 = AdamW(
        [
            dict(params=[model.embed.weight], lr=0.3),
            dict(params=[model.proj.weight], lr=1 / 320),
            dict(params=[p for p in model.parameters() if p.ndim < 2], lr=0.01),
        ],
        betas=(0.8, 0.95),
        eps=1e-10,
        weight_decay=0,
        fused=True,
    )
    soaph_kw = dict(
        lr=lr,
        momentum=0.95,
        beta_s=args.beta_s,
        beta_l=args.beta_l,
        beta_r=args.beta_r,
        beta2=args.beta2,
        v_gamma=args.v_gamma,
        denom_mode=args.denom_mode,
        q_freq=1,
        eps=1e-8,
        hyperball_eps=1e-10,
    )
    optimizer2 = SOAPH(qkv_named, **soaph_kw)
    optimizer3 = SOAPH(mlp_fc_named, **soaph_kw)
    optimizer4 = SOAPH(attn_proj_named, **soaph_kw)
    optimizer5 = SOAPH(mlp_proj_named, **soaph_kw)
    soaph_opts = (optimizer2, optimizer3, optimizer4, optimizer5)
    optimizers = [optimizer1, optimizer2, optimizer3, optimizer4, optimizer5]
    assert set(p for opt in optimizers for group in opt.param_groups for p in group["params"]) == set(model.parameters())

    # Assign owner rank matching each SOAPH optimizer's sharding
    soap_param_list = []
    for opt in soaph_opts:
        for group in opt.param_groups:
            for i, p in enumerate(group["params"]):
                p.owner = i % world_size
                soap_param_list.append(p)

    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]

    for opt in soaph_opts:
        for group in opt.param_groups:
            group["cooldown_frac"] = 1.0
            group["schedule_steps"] = lr_steps
            group["lr_power"] = lr_power
            group["lr_floor"] = lr_floor

    for group in optimizer1.param_groups:
        group["cooldown_frac"] = 0.4
        group["schedule_steps"] = train_steps
        group["lr_power"] = 1.0
        group["lr_floor"] = 0.0

    def _eta(progress: float, cooldown_frac: float, power: float = 1.0, floor: float = 0.0) -> float:
        if progress < 1.0 - cooldown_frac:
            return 1.0
        x = max(0.0, (1.0 - progress) / cooldown_frac)
        return floor + (1.0 - floor) * (x ** power)

    def set_hparams(step):
        for opt in optimizers:
            for group in opt.param_groups:
                schedule_steps = group.get("schedule_steps", train_steps)
                cooldown_frac = group.get("cooldown_frac", 1.0)
                power = group.get("lr_power", 1.0)
                floor = group.get("lr_floor", 0.0)
                progress = step / schedule_steps
                assert 0.0 <= progress < 1.0
                eta = _eta(progress=progress, cooldown_frac=cooldown_frac, power=power, floor=floor)
                group["lr"] = group["initial_lr"] * eta

    if rank == 0:
        (out / "config.json").write_text(json.dumps(dict(
            run_id=args.run_id,
            seed=args.seed,
            beta_s=args.beta_s,
            beta_l=args.beta_l,
            beta_r=args.beta_r,
            beta2=args.beta2,
            v_gamma=args.v_gamma,
            denom_mode=args.denom_mode,
            momentum=0.95,
            lr=lr,
            lr_steps=lr_steps,
            lr_power=lr_power,
            lr_floor=lr_floor,
            train_steps=train_steps,
            stop_step=stop_step,
            diag_interval=args.diag_interval,
            probe_seqs_per_rank=probe_n,
            world_size=world_size,
            base_record="Track 3 #27 / PR #302 (20260518_soaph)",
        ), indent=2))

    train_loader = distributed_data_generator("data/fineweb10B/fineweb_train_*.bin", batch_size)
    for p in model.parameters():
        dist.broadcast(p.detach(), 0)

    training_time = 0.0
    last_val_step = 0
    best_val = float("inf")
    first_step_le_328 = None
    last_val = float("nan")
    stop_reason = "completed"

    dist.barrier()
    t0 = time.perf_counter()
    for step in range(train_steps + 1):
        val_step_freq = 125 if step / train_steps < 0.9 else 25
        if step == stop_step or step == train_steps or step % val_step_freq == 0:
            dist.barrier()
            time_since_last_val = time.perf_counter() - t0
            step_avg = time_since_last_val / (step - last_val_step) if step > 0 else float("nan")
            last_val_step = step
            training_time += time_since_last_val
            model.eval()
            val_loss = torch.zeros((), device=device)
            with torch.no_grad():
                assert len(val_inputs) % mbs == 0
                for i in range(len(val_inputs) // mbs):
                    val_loss += model(val_inputs[i * mbs:(i + 1) * mbs], val_targets[i * mbs:(i + 1) * mbs])
            dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
            val_loss /= val_tokens
            val = float(val_loss.item())
            last_val = val
            if not math.isfinite(val):
                stop_reason = "nonfinite_validation_loss"
            else:
                best_val = min(best_val, val)
                if val <= 3.28 and first_step_le_328 is None:
                    first_step_le_328 = step
            print0(
                f"step:{step}/{train_steps} val_loss:{val:.5f} train_time:{training_time:.3f}s "
                f"step_avg:{1000 * step_avg:.2f}ms",
                console=True,
            )
            if rank == 0:
                with (out / "validation.jsonl").open("a") as f:
                    print(json.dumps(dict(
                        step=step,
                        val_loss=val if math.isfinite(val) else None,
                        train_seconds=training_time,
                        step_ms=(1000.0 * step_avg) if math.isfinite(step_avg) else None,
                    )), file=f)
            model.train()
            dist.barrier()
            t0 = time.perf_counter()

        if step >= stop_step or stop_reason != "completed":
            break

        step_t0 = time.perf_counter()
        inputs, targets = next(train_loader)
        assert len(inputs) % mbs == 0
        batch_loss = torch.zeros((), device=device)
        for i in range(len(inputs) // mbs):
            loss = model(inputs[i * mbs:(i + 1) * mbs], targets[i * mbs:(i + 1) * mbs])
            if not torch.isfinite(loss).all():
                stop_reason = f"nonfinite_train_loss_step_{step}"
                break
            batch_loss += loss.detach()
            loss.backward()
        if stop_reason != "completed":
            break

        dist.all_reduce(batch_loss)
        for name, p in model.named_parameters():
            assert p.grad is not None, name
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)

        step_1idx = step + 1
        run_diag_now = (
            args.diag_interval > 0
            and (
                step_1idx in EARLY_DIAG_STEPS
                or step_1idx % args.diag_interval == 0
                or step_1idx == stop_step
            )
        )

        if run_diag_now:
            dist.barrier()
            training_time += time.perf_counter() - t0
            collect_probe_signals(
                model=model,
                soap_params=soap_param_list,
                probe_inputs=probe_inputs,
                probe_targets=probe_targets,
                mbs=mbs,
                train_batch_size=batch_size,
            )

        set_hparams(step)
        for opt in soaph_opts:
            opt.collect_diag = run_diag_now
        for opt in optimizers:
            opt.step()
        for opt in soaph_opts:
            opt.collect_diag = False
        model.zero_grad(set_to_none=True)

        train_loss_val = float(batch_loss.item() / batch_size)
        if run_diag_now:
            local_recs = [r for opt in soaph_opts for r in opt.last_matrix_diagnostics]
            gathered = [None] * world_size if rank == 0 else None
            dist.gather_object(local_recs, gathered, dst=0)
            if rank == 0:
                all_records = sorted((r for shard in gathered for r in shard), key=lambda r: r["name"])
                with gzip.open(out / "matrix_diagnostics.jsonl.gz", "at") as gz:
                    for r in all_records:
                        gz.write(json.dumps(r) + "\n")
                step_dt_ms = (time.perf_counter() - step_t0) * 1000.0
                summary = diag_mod.aggregate_step_diagnostics(
                    all_records,
                    run_id=args.run_id,
                    step=step_1idx,
                    train_loss=train_loss_val,
                    lr=float(optimizer2.param_groups[0]["lr"]),
                    mu=0.95,
                    step_ms=float(step_dt_ms),
                )
                with (out / "diagnostics.jsonl").open("a") as f:
                    print(json.dumps(summary), file=f)
                def _fmt(v):
                    return f"{v:.4f}" if v is not None else "n/a"
                print0(
                    f"[diag step {step_1idx}] train={train_loss_val:.4f} "
                    f"rot_r={_fmt(summary['med_row_eigvec_rot_mean'])} "
                    f"drift32_r={_fmt(summary['med_row_subspace_drift_k32'])} "
                    f"s_inc={_fmt(summary['med_second_moment_inconsistency'])} "
                    f"er_r={_fmt(summary['med_row_eff_rank_frac'])} "
                    f"diagM={_fmt(summary['med_diag_momentum_energy'])} "
                    f"indepCos={_fmt(summary['med_soap_indep_grad_cosine'])} "
                    f"dAct={_fmt(summary['med_rel_activation_change'])}",
                    console=True,
                )
            dist.barrier()
            t0 = time.perf_counter()
        elif step_1idx % 25 == 0 and rank == 0:
            with (out / "train_loss.jsonl").open("a") as f:
                print(json.dumps(dict(
                    step=step_1idx,
                    train_loss=train_loss_val,
                    lr=float(optimizer2.param_groups[0]["lr"]),
                )), file=f)

    if rank == 0:
        result = dict(
            run_id=args.run_id,
            seed=args.seed,
            beta_s=float(args.beta_s),
            beta_l=float(args.beta_l),
            beta_r=float(args.beta_r),
            beta2=float(args.beta2),
            v_gamma=float(args.v_gamma),
            denom_mode=args.denom_mode,
            step=last_val_step,
            final_val_loss=last_val if math.isfinite(last_val) else None,
            best_val_loss=best_val if math.isfinite(best_val) else None,
            first_step_le_328=first_step_le_328,
            training_seconds=float(training_time),
            stop_reason=stop_reason,
            world_size=world_size,
        )
        (out / "result.json").write_text(json.dumps(result, indent=2))
        print0(f"FINAL RESULT: {json.dumps(result)}", console=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
