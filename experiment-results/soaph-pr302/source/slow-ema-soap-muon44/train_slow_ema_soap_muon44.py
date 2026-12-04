"""
train_slow_ema_soap_muon44.py

Controlled surgical swap on modded-nanogpt Track 3 #44 (PR #321, clean-simplified-soaph)
testing a denoised-gradient eigenbasis for SOAP:

    M_t = mu * M_{t-1} + (1 - mu) * G_t          (with Track 3 #44 Nesterov lookahead)
    H_t = beta_s * H_{t-1} + (1 - beta_s) * G_t  (denoised gradient EMA for Kronecker basis)
    L_t = beta_L * L_{t-1} + (1 - beta_L) * H_t H_t^T
    R_t = beta_R * R_{t-1} + (1 - beta_R) * H_t^T H_t
    U_t, V_t = QR-tracked eigenbasis of (L_t, R_t)
    S_t = beta_2 * S_{t-1} + (1 - beta_2) * (U_t^T G_t V_t)^2   (or projected M_t via --s-source)
    D_t = U_t ((U_t^T M_t V_t) / sqrt(S_t + v_gamma * mean(S_t) + eps^2)) V_t^T

Setting --beta-s 0.0 --beta-l 0.90 --beta-r 0.90 --v-gamma 0.0 --s-source momentum
recovers the exact Track 3 #44 gradient-SOAP baseline.

Includes a zero-perturbation diagnostic suite (diagnostics.py) tracking all 33 metrics across:
  Performance, Basis stability, Signal concentration, Rank collapse,
  Noise suppression, Non-stationarity, and Optimization.
"""

import os
import sys
with open(sys.argv[0]) as f:
    code = f.read()

import argparse
import asyncio
import gzip
import json
import math
import time
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnostics as diag_mod

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

try:
    import qualia
except ImportError:
    qualia = None


torch.backends.cuda.enable_cudnn_sdp(False)


# Hardcoded Track 3 #44 schedule and optimizer constants (verbatim from PR #321)
FINAL_TRAIN_STEPS = 2900
FINAL_SCHEDULE_STEPS = 2900
FINAL_LR_POWER = 1.2
ADAM_EMBED_POWER_C = 4.976805410800738e-05
ADAM_PROJ_POWER_C = 5.184172302917436e-07
ADAM_OTHER_POWER_C = 1.6589351369335795e-06
MUON_POWER_C = 3.3169534699576625e-06
MU = 0.95
MUON_LR = 0.0375
TARGET_UW = 0.3825
SOAP_TARGET_UW = TARGET_UW
NONSOAP_TARGET_UW = TARGET_UW
SOAP_BETA2 = 0.90
SOAP_PRECONDITION_FREQUENCY = 1
SOAP_DENOM_POWER = 0.50
ATTN_EARLY_TRUST_FLOOR = 0.45
ATTN_EARLY_TRUST_CAP = 0.85
ATTN_TRUST_FLOOR_END_STEP = 1375
ATTN_TRUST_FLOOR_FADE_END_STEP = 1625
ATTN_TRUST_MIN_AGREE = 0.20
ATTN_TRUST_MIN_GRAD_ALIGN = 0.00
ATTN_TRUST_POWER = 1.00
RADIAL_OUTWARD_SCALE = 0.5
RADIAL_INWARD_SCALE = 1.0
HEAD_DIM = 128

_MU_MIN = 0.85
_MU_MAX = 0.95
_MU_WARMUP_STEPS = 300
_MU_COOLDOWN_STEPS = 200

_DI_FC_ALPHA = 0.30
_CGI_ALPHA = 0.125
_CGI_PAIR_FROM_LAYER = 6
_CGI_HEAD_MEAN_SHRINK = 0.50

EXTRA_VAL_STEPS = {
    2700, 2705, 2710, 2715, 2720, 2725, 2730, 2735, 2740, 2745,
    2750, 2755, 2760, 2765, 2770, 2775, 2780, 2785, 2790, 2795,
    2800, 2805, 2810, 2820, 2830, 2840, 2850, 2860, 2870, 2880,
    2890, 2895, 2900,
}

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
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    files = sorted(Path.cwd().glob(filename_pattern))
    assert len(files) > 0, f"No files matched {filename_pattern} in {Path.cwd()}"
    assert batch_size % world_size == 0
    local_batch_size = batch_size // world_size
    file_iter = iter(files)
    tokens, pos = _load_data_shard(next(file_iter)), 0
    while True:
        if pos + batch_size + 1 >= len(tokens):
            tokens, pos = _load_data_shard(next(file_iter)), 0
        buf = tokens[pos + rank * local_batch_size:][:local_batch_size + 1]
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
    """Accumulate local input Gram X^T X during the diagnostic probe forward pass."""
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
    """Zero-perturbation probe pass on an independent validation batch at the current weights W_t.

    Computes and attaches (only on each parameter's owner rank):
      - p._indep_grad: independent-batch gradient G_independent at W_t (scaled to train_batch_size)
      - p._probe_act_cov: input activation Gram C_X = X^T X / N for ||delta_W X||_F / ||W X||_F
    Restores all original p.grad and RNG state bit-for-bit.
    """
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
#             Architecture             #
########################################

def norm(x: Tensor):
    return F.rms_norm(x, (x.size(-1),))


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return (norm(x.float()) * self.gains).type_as(x)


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
        q, k = norm(q), norm(k)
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

def gram_frobenius_norm_estimate(G: Tensor, keepdim: bool = False, eps: float = 1e-10) -> Tensor:
    X = G.float()
    gram = X.mT @ X if X.size(-2) > X.size(-1) else X @ X.mT
    return gram.norm(dim=(-2, -1), keepdim=keepdim).sqrt().clamp_min(eps)


def _ns_inner(X: Tensor) -> Tensor:
    a, b, c = 2, -1.5, 0.5
    for _ in range(12):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X


def zeropower_via_newtonschulz5(G: Tensor) -> Tensor:
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / gram_frobenius_norm_estimate(X, keepdim=True, eps=1e-7).to(X.dtype)
    X = _ns_inner(X)
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


def should_soap_param(name: str) -> bool:
    return (
        name.endswith(".mlp.fc.weight")
        or name.endswith(".mlp.proj.weight")
        or name.endswith(".attn.proj.weight")
        or name.endswith(".attn.q.weight")
        or name.endswith(".attn.k.weight")
        or name.endswith(".attn.v.weight")
    )


def is_attn_proj_param(name: str) -> bool:
    return name.endswith(".attn.proj.weight")


def is_attn_param(name: str) -> bool:
    return (
        name.endswith(".attn.q.weight")
        or name.endswith(".attn.k.weight")
        or name.endswith(".attn.v.weight")
        or name.endswith(".attn.proj.weight")
    )


def tensor_cosine(a: Tensor, b: Tensor, eps: float = 1e-8) -> Tensor:
    a_f, b_f = a.float(), b.float()
    return (a_f * b_f).sum() / (a_f.norm() * b_f.norm()).clamp_min(eps)


def trust_gate(raw: Tensor, soap: Tensor, grad: Tensor, eps: float = 1e-8) -> Tensor:
    raw_grad = tensor_cosine(raw, grad, eps)
    soap_grad = tensor_cosine(soap, grad, eps)
    soap_raw = tensor_cosine(soap, raw, eps)

    agree_gate = ((soap_raw - ATTN_TRUST_MIN_AGREE) / (1 - ATTN_TRUST_MIN_AGREE)).clamp(0, 1)
    denom = (raw_grad - ATTN_TRUST_MIN_GRAD_ALIGN).clamp_min(eps)
    grad_gate = ((soap_grad - ATTN_TRUST_MIN_GRAD_ALIGN) / denom).clamp(0, 1)
    gate = (agree_gate * grad_gate).clamp(0, 1)
    if ATTN_TRUST_POWER != 1.0:
        gate = gate.pow(ATTN_TRUST_POWER)
    return gate


def early_trust_floor_for_step(step: int) -> float:
    if ATTN_TRUST_FLOOR_FADE_END_STEP <= ATTN_TRUST_FLOOR_END_STEP:
        return 0.0 if step >= ATTN_TRUST_FLOOR_FADE_END_STEP else ATTN_EARLY_TRUST_FLOOR
    if step < ATTN_TRUST_FLOOR_END_STEP:
        return ATTN_EARLY_TRUST_FLOOR
    if step >= ATTN_TRUST_FLOOR_FADE_END_STEP:
        return 0.0
    return ATTN_EARLY_TRUST_FLOOR * (
        ATTN_TRUST_FLOOR_FADE_END_STEP - step
    ) / (ATTN_TRUST_FLOOR_FADE_END_STEP - ATTN_TRUST_FLOOR_END_STEP)


def bounded_trust_gate(gate: Tensor, step: int) -> Tensor:
    floor = early_trust_floor_for_step(step)
    cap = ATTN_EARLY_TRUST_CAP if step < ATTN_TRUST_FLOOR_FADE_END_STEP else 1.0
    return gate.clamp(min=floor, max=cap)


def norm_preserving_blend(raw: Tensor, soap: Tensor, gate: Tensor, eps: float = 1e-8) -> Tensor:
    blended = raw + (soap - raw) * gate.to(raw.dtype)
    raw_norm = gram_frobenius_norm_estimate(raw, eps=eps)
    blended_norm = gram_frobenius_norm_estimate(blended, eps=eps)
    return (blended * (raw_norm / blended_norm).to(blended.dtype)).to(raw.dtype)


def scale_radial_update(update: Tensor, param: Tensor, eps: float = 1e-12) -> Tensor:
    update_f = update.float()
    param_f = param.float()
    denom = (param_f * param_f).sum().clamp_min(eps)
    coeff = (update_f * param_f).sum() / denom
    radial = coeff * param_f
    tangential = update_f - radial
    radial_scale = torch.where(
        coeff < 0,
        update_f.new_tensor(RADIAL_OUTWARD_SCALE),
        update_f.new_tensor(RADIAL_INWARD_SCALE),
    )
    return (tangential + radial_scale * radial).to(update.dtype)


def target_radius_after_update(param: Tensor, update: Tensor, lr: float, eps: float = 1e-8) -> Tensor:
    param_f = param.float()
    update_f = update.float()
    before_norm = param_f.norm().clamp_min(eps)
    radial_delta = -lr * (update_f * param_f).sum() / before_norm
    return (before_norm + radial_delta).clamp_min(eps)


def rescale_to_radius(param: Tensor, target_norm: Tensor, eps: float = 1e-8):
    after_norm = param.float().norm().clamp_min(eps)
    param.mul_((target_norm / after_norm).to(param.dtype))


def damp_covariance(mat: Tensor, cov_gamma: float, eps: float = 1e-8) -> Tensor:
    """Trace-scaled Tikhonov damping: mat + (cov_gamma * tr(mat)/d + eps) * I."""
    if cov_gamma <= 0.0:
        return mat
    ridge = cov_gamma * mat.diagonal().mean().clamp_min(0.0) + eps
    damped = mat.clone()
    damped.diagonal().add_(ridge)
    return damped


def soap_eigenbasis(mat: Tensor, cov_gamma: float = 0.0) -> Tensor:
    m = damp_covariance(mat, cov_gamma) if cov_gamma > 0.0 else mat
    eye_eps = 1e-30 * torch.eye(m.size(0), device=m.device, dtype=m.dtype)
    try:
        _, q = torch.linalg.eigh(m + eye_eps)
    except RuntimeError:
        _, q = torch.linalg.eigh(m.double() + 1e-30 * torch.eye(m.size(0), device=m.device, dtype=torch.float64))
        q = q.float()
    return torch.flip(q, [1])


def soap_basis_qr(
    row_gg: Tensor,
    col_gg: Tensor,
    q_row: Tensor,
    q_col: Tensor,
    exp_avg_sq: Tensor,
    row_cov_gamma: float = 0.0,
    col_cov_gamma: float = 0.0,
    collect_diag: bool = False,
):
    row_eff = damp_covariance(row_gg, row_cov_gamma) if row_cov_gamma > 0.0 else row_gg
    row_mq = row_eff @ q_row
    row_eig = (q_row * row_mq).sum(dim=0)
    row_sort = torch.argsort(row_eig, descending=True)
    q_row_sorted = q_row[:, row_sort]
    exp_avg_sq = exp_avg_sq.index_select(0, row_sort)
    q_row_new, _ = torch.linalg.qr(row_mq[:, row_sort])

    col_eff = damp_covariance(col_gg, col_cov_gamma) if col_cov_gamma > 0.0 else col_gg
    col_mq = col_eff @ q_col
    col_eig = (q_col * col_mq).sum(dim=0)
    col_sort = torch.argsort(col_eig, descending=True)
    q_col_sorted = q_col[:, col_sort]
    exp_avg_sq = exp_avg_sq.index_select(1, col_sort)
    q_col_new, _ = torch.linalg.qr(col_mq[:, col_sort])

    qr_diag = None
    if collect_diag:
        qr_diag = dict(
            row_change=diag_mod.compute_basis_change_metrics(q_row_sorted, q_row_new),
            col_change=diag_mod.compute_basis_change_metrics(q_col_sorted, q_col_new),
            second_moment_inconsistency=diag_mod.compute_second_moment_inconsistency(
                q_row_sorted, q_col_sorted, q_row_new, q_col_new, exp_avg_sq
            ),
        )

    return q_row_new, q_col_new, exp_avg_sq, qr_diag


def soap_precondition_momentum(
    update: Tensor,
    grad: Tensor,
    state: dict,
    beta2: float = SOAP_BETA2,
    eps: float = 1e-8,
    v_gamma: float = 0.01,
    s_source: str = "raw_grad",
    collect_diag: bool = False,
):
    """Project into (q_row, q_col) eigenbasis and normalize by trace-scaled Tikhonov-damped S_t.

    Returns (precond, noise_diag) where noise_diag is None unless collect_diag=True.
    """
    update_f = update.float()
    if state["q_row"] is None:
        empty_diag = diag_mod.compute_noise_suppression_metrics(None, None, None, v_gamma, eps) if collect_diag else None
        return update, empty_diag
    q_row, q_col = state["q_row"], state["q_col"]
    projected_m = q_row.T @ update_f @ q_col
    if s_source == "raw_grad":
        projected_s = q_row.T @ grad.float() @ q_col
    elif s_source == "momentum":
        projected_s = projected_m
    else:
        raise ValueError(f"Unsupported s_source: {s_source}")

    state["exp_avg_sq"].mul_(beta2).add_(projected_s.square(), alpha=1.0 - beta2)
    v = state["exp_avg_sq"]
    if v_gamma > 0.0:
        ridge = v_gamma * v.mean() + eps * eps
        denom = (v + ridge).pow(SOAP_DENOM_POWER)
    else:
        denom = v.clamp_min(eps * eps).pow(SOAP_DENOM_POWER)

    noise_diag = (
        diag_mod.compute_noise_suppression_metrics(projected_m, v, denom, v_gamma=v_gamma, eps=eps)
        if collect_diag
        else None
    )

    precond = q_row @ (projected_m / denom) @ q_col.T
    precond.mul_(
        gram_frobenius_norm_estimate(update_f, eps=eps)
        / gram_frobenius_norm_estimate(precond, eps=eps)
    )
    return precond.to(update.dtype), noise_diag


def soap_update_preconditioner(
    grad: Tensor,
    state: dict,
    beta_s: float = 0.90,
    beta_l: float = 0.95,
    beta_r: float = 0.95,
    precondition_frequency: int = SOAP_PRECONDITION_FREQUENCY,
    cov_gamma: float = 0.0,
    bias_correct_h: bool = False,
    collect_diag: bool = False,
):
    grad_f = grad.float()
    if beta_s > 0.0:
        state["basis_ema"].lerp_(grad_f, 1.0 - beta_s)
        h = state["basis_ema"]
        if bias_correct_h:
            h = h / (1.0 - (beta_s ** (state["soap_step"] + 1)))
    else:
        h = grad_f

    hh_t = h @ h.T
    h_th = h.T @ h

    row_gram_pert = None
    col_gram_pert = None
    if collect_diag:
        row_prev_norm = float(state["row_gg"].norm().item())
        if row_prev_norm > 1e-30:
            row_gram_pert = float((1.0 - beta_l) * (hh_t - state["row_gg"]).norm().item() / row_prev_norm)
        col_prev_norm = float(state["col_gg"].norm().item())
        if col_prev_norm > 1e-30:
            col_gram_pert = float((1.0 - beta_r) * (h_th - state["col_gg"]).norm().item() / col_prev_norm)

    state["row_gg"].lerp_(hh_t, 1.0 - beta_l)
    state["col_gg"].lerp_(h_th, 1.0 - beta_r)

    qr_diag = None
    if state["q_row"] is None:
        state["q_row"] = soap_eigenbasis(state["row_gg"], cov_gamma=cov_gamma)
        state["q_col"] = soap_eigenbasis(state["col_gg"], cov_gamma=cov_gamma)
    elif state["soap_step"] > 0 and state["soap_step"] % precondition_frequency == 0:
        state["q_row"], state["q_col"], state["exp_avg_sq"], qr_diag = soap_basis_qr(
            state["row_gg"],
            state["col_gg"],
            state["q_row"],
            state["q_col"],
            state["exp_avg_sq"],
            row_cov_gamma=cov_gamma,
            col_cov_gamma=cov_gamma,
            collect_diag=collect_diag,
        )
    state["soap_step"] += 1

    if not collect_diag:
        return None, h

    if qr_diag is None:
        empty_change = diag_mod.compute_basis_change_metrics(None, state["q_row"])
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
    return basis_diag, h


def muon_update(update):
    update = zeropower_via_newtonschulz5(update)
    update *= max(1, update.size(-2) / update.size(-1)) ** 0.5
    return update


class Muon(torch.optim.Optimizer):
    def __init__(
        self,
        named_params,
        lr=0.02,
        weight_decay=0,
        mu=0.95,
        beta_s=0.90,
        beta_l=0.95,
        beta_r=0.95,
        beta2=SOAP_BETA2,
        v_gamma=0.01,
        cov_gamma=0.0,
        s_source="raw_grad",
        bias_correct_h=False,
        update_basis_before_step=False,
    ):
        assert isinstance(named_params, list) and len(named_params) >= 1
        assert 0.0 <= beta_s < 1.0, f"beta_s must be in [0, 1), got {beta_s}"
        assert 0.0 <= beta_l < 1.0, f"beta_l must be in [0, 1), got {beta_l}"
        assert 0.0 <= beta_r < 1.0, f"beta_r must be in [0, 1), got {beta_r}"
        assert 0.0 <= beta2 < 1.0, f"beta2 must be in [0, 1), got {beta2}"
        self.param_names = {p: n for n, p in named_params}
        self.soap_params = {p for n, p in named_params if should_soap_param(n)}
        self.attn_soap_params = {p for n, p in named_params if should_soap_param(n) and is_attn_param(n)}
        self.attn_proj_soap_params = {p for n, p in named_params if should_soap_param(n) and is_attn_proj_param(n)}
        self.beta_s = beta_s
        self.beta_l = beta_l
        self.beta_r = beta_r
        self.beta2 = beta2
        self.v_gamma = v_gamma
        self.cov_gamma = cov_gamma
        self.s_source = s_source
        self.bias_correct_h = bias_correct_h
        self.update_basis_before_step = update_basis_before_step
        self.step_count = 0
        self.collect_diag = False
        self.last_matrix_diagnostics = []
        params = sorted([p for _, p in named_params], key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        self.last_matrix_diagnostics = []
        for group in self.param_groups:
            params = group["params"]
            pad_n = (world_size - len(params) % world_size) % world_size
            params_pad = params + [torch.empty_like(params[-1])] * pad_n
            for base_i in range(0, len(params), world_size):
                if base_i + rank < len(params):
                    p = params[base_i + rank]
                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum"] = torch.zeros_like(p)
                        if p in self.soap_params:
                            state["basis_ema"] = torch.zeros_like(p, dtype=torch.float32)
                            state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                            state["row_gg"] = torch.zeros(p.size(0), p.size(0), dtype=torch.float32, device=p.device)
                            state["col_gg"] = torch.zeros(p.size(1), p.size(1), dtype=torch.float32, device=p.device)
                            state["q_row"] = None
                            state["q_col"] = None
                            state["soap_step"] = 0
                    grad = p.grad
                    w_before = p.detach().float().clone() if self.collect_diag else None
                    state["momentum"].lerp_(grad, 1 - group["mu"])
                    momentum_update = grad.lerp(state["momentum"], group["mu"])
                    raw_momentum_for_diag = momentum_update.detach().float().clone() if self.collect_diag else None
                    is_attn_soap = p in self.attn_soap_params
                    use_soap = p in self.soap_params

                    basis_diag = None
                    slow_h = None
                    if use_soap and self.update_basis_before_step:
                        basis_diag, slow_h = soap_update_preconditioner(
                            grad,
                            state,
                            beta_s=self.beta_s,
                            beta_l=self.beta_l,
                            beta_r=self.beta_r,
                            cov_gamma=self.cov_gamma,
                            bias_correct_h=self.bias_correct_h,
                            collect_diag=self.collect_diag,
                        )

                    soap_d_for_diag = None
                    noise_diag = None
                    trust_gate_val = None
                    soap_raw_cos = None
                    if use_soap:
                        has_basis = state["q_row"] is not None
                        if is_attn_soap:
                            soap_update, noise_diag = soap_precondition_momentum(
                                momentum_update,
                                grad,
                                state,
                                beta2=self.beta2,
                                v_gamma=self.v_gamma,
                                s_source=self.s_source,
                                collect_diag=self.collect_diag,
                            )
                            if self.collect_diag and has_basis:
                                soap_d_for_diag = soap_update.detach().float().clone()
                                soap_raw_cos = float(tensor_cosine(momentum_update, soap_update).item())
                            if p in self.attn_proj_soap_params:
                                gate = bounded_trust_gate(
                                    trust_gate(momentum_update, soap_update, grad),
                                    self.step_count,
                                )
                                if self.collect_diag:
                                    trust_gate_val = float(gate.item())
                            else:
                                gate = torch.ones((), dtype=torch.float32, device=p.device)
                            momentum_update = norm_preserving_blend(momentum_update, soap_update, gate)
                        else:
                            raw_m = momentum_update
                            momentum_update, noise_diag = soap_precondition_momentum(
                                momentum_update,
                                grad,
                                state,
                                beta2=self.beta2,
                                v_gamma=self.v_gamma,
                                s_source=self.s_source,
                                collect_diag=self.collect_diag,
                            )
                            if self.collect_diag and has_basis:
                                soap_d_for_diag = momentum_update.detach().float().clone()
                                soap_raw_cos = float(tensor_cosine(raw_m, momentum_update).item())

                    update = muon_update(momentum_update)
                    update = scale_radial_update(update, p)
                    p_fro = p.float().norm().clamp_min(1e-8)
                    u_fro = update.float().norm().clamp_min(1e-8)
                    cur_uw = u_fro / p_fro
                    target_uw = SOAP_TARGET_UW if use_soap else NONSOAP_TARGET_UW
                    scale = torch.where(cur_uw < target_uw, target_uw * p_fro / u_fro, torch.ones_like(p_fro))
                    update = update * scale.to(update.dtype)
                    target_radius = target_radius_after_update(p, update, group["lr"])
                    p.add_(update, alpha=-group["lr"])
                    rescale_to_radius(p, target_radius)

                    if use_soap and not self.update_basis_before_step:
                        basis_diag, slow_h = soap_update_preconditioner(
                            grad,
                            state,
                            beta_s=self.beta_s,
                            beta_l=self.beta_l,
                            beta_r=self.beta_r,
                            cov_gamma=self.cov_gamma,
                            bias_correct_h=self.bias_correct_h,
                            collect_diag=self.collect_diag,
                        )

                    if self.collect_diag and use_soap:
                        delta_w = p.detach().float() - w_before
                        indep_grad = getattr(p, "_indep_grad", None)
                        probe_act_cov = getattr(p, "_probe_act_cov", None)
                        if hasattr(p, "_indep_grad"):
                            del p._indep_grad
                        if hasattr(p, "_probe_act_cov"):
                            del p._probe_act_cov
                        if noise_diag is None:
                            noise_diag = diag_mod.compute_noise_suppression_metrics(None, None, None, self.v_gamma)
                        rec = diag_mod.compute_matrix_diagnostics(
                            name=self.param_names[p],
                            step=self.step_count + 1,
                            lr=group["lr"],
                            w_before=w_before,
                            delta_w=delta_w,
                            grad=grad,
                            fast_m=raw_momentum_for_diag,
                            slow_h=slow_h,
                            soap_d=soap_d_for_diag,
                            q_row=state["q_row"],
                            q_col=state["q_col"],
                            row_gg=state["row_gg"],
                            col_gg=state["col_gg"],
                            basis_diag=basis_diag,
                            noise_diag=noise_diag,
                            indep_grad=indep_grad,
                            probe_act_cov=probe_act_cov,
                            trust_gate_val=trust_gate_val,
                            soap_raw_cosine=soap_raw_cos,
                        )
                        self.last_matrix_diagnostics.append(rec)
                if world_size > 1:
                    dist.all_gather(params_pad[base_i:base_i + world_size], params_pad[base_i + rank])
        self.step_count += 1


class Adam(torch.optim.Optimizer):
    """Bias-correction-free Adam for aux (<2D) param groups (verbatim from Track 3 #44)."""
    def __init__(self, params, lr=0.01, betas=(0.8, 0.99), eps=1e-10):
        defaults = dict(lr=lr, betas=betas, eps=eps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                exp_avg.lerp_(grad, 1 - beta1)
                exp_avg_sq.lerp_(grad.float().square(), 1 - beta2)
                adam_dir = exp_avg.float() / (exp_avg_sq.sqrt() + eps)
                p.add_(adam_dir.to(p.dtype), alpha=-group["lr"])


class EMA_Nesterov(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        inner_optimizer,
        lookahead_stepsize=0,
        use_scheduled_lookahead_stepsize=True,
        lookahead_ema=0.9,
        prefill_steps=0,
        rest_steps=0,
    ):
        if lookahead_stepsize < 0.0:
            raise ValueError(f"Invalid momentum value: {lookahead_stepsize}")
        super().__init__(params, {})
        self.inner_optimizer = inner_optimizer
        self.use_scheduled_lookahead_stepsize = use_scheduled_lookahead_stepsize
        self.lookahead_stepsize = lookahead_stepsize
        self.lookahead_ema = lookahead_ema
        self.prefill_steps = prefill_steps
        self.rest_steps = rest_steps
        self.it = 0
        self.lookahead_status = False
        self.current_lookahead_stepsize = 0
        self.initialize_buffers()

    @torch.no_grad()
    def initialize_buffers(self):
        for group in self.param_groups:
            for p in group["params"]:
                param_state = self.state[p]
                if "prev_params" not in param_state:
                    param_state["prev_params"] = (p.clone(), self.it)
                if "lookahead_buffer" not in param_state:
                    param_state["lookahead_buffer"] = (torch.zeros_like(p), -1)

    def get_lr_lambda(self):
        if isinstance(self.inner_optimizer, list):
            return self.inner_optimizer[0].param_groups[0]["lr"] / self.inner_optimizer[0].param_groups[0]["initial_lr"]
        return self.inner_optimizer.param_groups[0]["lr"] / self.inner_optimizer.param_groups[0]["initial_lr"]

    @torch.no_grad()
    def lookahead_step(self):
        if self.use_scheduled_lookahead_stepsize:
            lookahead_stepsize = self.lookahead_stepsize * self.get_lr_lambda()
        else:
            lookahead_stepsize = self.lookahead_stepsize
        self.current_lookahead_stepsize = lookahead_stepsize
        for group in self.param_groups:
            for p in group["params"]:
                lookahead = self.state[p]["lookahead_buffer"][0]
                p.add_(lookahead, alpha=lookahead_stepsize)

    @torch.no_grad()
    def accum_lookahead(self):
        lookahead_ema = self.lookahead_ema
        for group in self.param_groups:
            for p in group["params"]:
                param_state = self.state[p]
                look = p.add(param_state["prev_params"][0], alpha=-1)
                buf = param_state["lookahead_buffer"][0]
                param_state["lookahead_buffer"] = (buf.lerp_(look, 1 - lookahead_ema), self.it)
                param_state["prev_params"] = (param_state["prev_params"][0].copy_(p), self.it)

    @torch.no_grad()
    def nesterov_step(self):
        if self.it + 1 > self.prefill_steps and self.it < self.rest_steps and not self.lookahead_status:
            self.lookahead_step()
        else:
            self.current_lookahead_stepsize = 0
        self.lookahead_status = True

    @torch.no_grad()
    def step(self):
        if not self.lookahead_status:
            raise ValueError("optimizer.nesterov_step() should be invoked before model forward pass.")
        if isinstance(self.inner_optimizer, list):
            for opt in self.inner_optimizer:
                opt.step()
        else:
            self.inner_optimizer.step()
        self.accum_lookahead()
        self.lookahead_status = False
        self.it += 1


########################################
#          Qualia Live Tables          #
########################################

class LiveTableLogger:
    def __init__(self, enabled: bool):
        self.enabled = enabled and (qualia is not None)
        self.loop = None
        self.val_tbl = None
        self.diag_tbl = None
        self.summary_tbl = None
        if self.enabled:
            self.loop = asyncio.new_event_loop()
            ids_path = Path("experiment-results/soaph-pr302/source/slow-ema-soap-muon44/table_ids.json")
            if ids_path.exists():
                ids = json.loads(ids_path.read_text())
                self.val_tbl = qualia.table(table_id=ids["val_table_id"])
                self.diag_tbl = qualia.table(table_id=ids["diag_table_id"])
                self.summary_tbl = qualia.table(table_id=ids["summary_table_id"])
            else:
                self.val_tbl = qualia.table("slow-ema-soap-muon44-val")
                self.diag_tbl = qualia.table("slow-ema-soap-muon44-diag")
                self.summary_tbl = qualia.table("slow-ema-soap-muon44-summary")

    def write(self, tbl, record: dict, row_id: str):
        if not self.enabled or tbl is None:
            return
        try:
            self.loop.run_until_complete(tbl.write([record], row_ids=[row_id]))
            self.loop.run_until_complete(tbl.flush())
        except Exception as exc:
            print(f"[qualia-table-warn] {row_id}: {exc}", file=sys.stderr, flush=True)

    def close(self):
        if not self.enabled or self.loop is None:
            return
        for tbl in (self.val_tbl, self.diag_tbl, self.summary_tbl):
            try:
                self.loop.run_until_complete(tbl.flush())
            except Exception as exc:
                print(f"[qualia-table-flush-warn] {exc}", file=sys.stderr, flush=True)
        self.loop.close()


########################################
#            Schedule & Init           #
########################################

def headmean_antithetic_pair(shape, *, device, layer_idx: int, seed: int, head_dim: int = HEAD_DIM):
    width = shape[-1]
    if width % head_dim != 0:
        s0 = (torch.randint(0, 2, shape, device=device, dtype=torch.float32) * 2 - 1)
        return s0, -s0
    gen = torch.Generator(device=device)
    gen.manual_seed(0xA9170000 + seed * 1009 + layer_idx * 9176)
    heads0, heads1 = [], []
    for _ in range(width // head_dim):
        h0 = (torch.randint(0, 2, (head_dim,), device=device, generator=gen, dtype=torch.int64) * 2 - 1).float()
        plus0 = int((h0 > 0).sum().item())
        plus0 = int(round(head_dim / 2 + _CGI_HEAD_MEAN_SHRINK * (plus0 - head_dim / 2)))
        plus0 = max(0, min(head_dim, plus0))
        h0 = torch.cat([
            torch.ones(plus0, device=device, dtype=torch.float32),
            -torch.ones(head_dim - plus0, device=device, dtype=torch.float32),
        ])
        h0 = h0[torch.randperm(head_dim, device=device, generator=gen)]
        plus1 = head_dim - plus0
        h1 = torch.cat([
            torch.ones(plus1, device=device, dtype=torch.float32),
            -torch.ones(head_dim - plus1, device=device, dtype=torch.float32),
        ])
        h1 = h1[torch.randperm(head_dim, device=device, generator=gen)]
        heads0.append(h0)
        heads1.append(h1)
    return torch.cat(heads0).reshape(shape), torch.cat(heads1).reshape(shape)


def _lr(step, initial_lr, power_c, power=1.0):
    t_end = FINAL_SCHEDULE_STEPS
    downward_lr = power_c * max(0.0, t_end - step) ** power
    return min(initial_lr, downward_lr)


def _muon_mu_at_step(step, train_steps):
    cd_start = train_steps - _MU_COOLDOWN_STEPS
    if step < _MU_WARMUP_STEPS:
        frac = step / max(_MU_WARMUP_STEPS, 1)
        return _MU_MIN + frac * (_MU_MAX - _MU_MIN)
    elif step > cd_start:
        frac = (step - cd_start) / max(_MU_COOLDOWN_STEPS, 1)
        return _MU_MAX - frac * (_MU_MAX - _MU_MIN)
    return _MU_MAX


def parse_track3_44_ref(ref_path: Path) -> dict[int, float]:
    curve = {}
    if not ref_path.exists():
        return curve
    for line in ref_path.read_text().splitlines():
        if line.startswith("step:") and "val_loss:" in line:
            parts = line.split()
            step = int(parts[0].split(":")[1].split("/")[0])
            val = float(parts[1].split(":")[1])
            curve[step] = val
    return curve


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--beta-s", type=float, default=0.90, help="EMA decay for basis gradient H_t (0.0 = raw G_t)")
    parser.add_argument("--beta-l", type=float, default=0.95, help="EMA decay for left Kronecker factor L_t")
    parser.add_argument("--beta-r", type=float, default=0.95, help="EMA decay for right Kronecker factor R_t")
    parser.add_argument("--beta2", type=float, default=SOAP_BETA2, help="EMA decay for rotated second moment S_t")
    parser.add_argument("--v-gamma", type=float, default=0.01, help="Trace-scaled ridge gamma on S_t (0.0 = Track 3 #44 eps-only)")
    parser.add_argument("--cov-gamma", type=float, default=0.0, help="Optional trace-scaled ridge on L_t and R_t")
    parser.add_argument("--s-source", choices=["raw_grad", "momentum"], default="raw_grad", help="Tensor whose rotated square updates S_t")
    parser.add_argument("--bias-correct-h", action="store_true", help="Apply 1/(1 - beta_s^t) bias correction to H_t before outer products")
    parser.add_argument("--update-basis-before-step", action="store_true", help="Update H_t, L_t, R_t, U_t, V_t before preconditioning at step t")
    parser.add_argument("--diag-interval", type=int, default=125, help="Step cadence for full 33-metric diagnostics (0 disables)")
    parser.add_argument("--probe-seqs-per-rank", type=int, default=64, help="Validation sequences per rank for G_independent and ||delta_W X||/||W X||")
    parser.add_argument("--ref-path", type=str, default="experiment-results/activation-soap-muon44/ref_track3_44.txt")
    parser.add_argument("--stop-step", type=int, default=FINAL_TRAIN_STEPS)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--no-qualia-tables", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    dist.init_process_group(backend="nccl", device_id=device)
    dist.barrier()
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    assert 8 % world_size == 0

    out = Path(args.out_dir)
    ref_curve = parse_track3_44_ref(Path(args.ref_path))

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
        f"PyTorch {torch.version.__version__} CUDA {torch.version.cuda} "
        f"device={torch.cuda.get_device_name(device)} world_size={world_size}"
    )
    print0(f"Args: {vars(args)}")
    print0("=" * 100)

    val_tokens = 20 * 524288
    batch_size = 8 * 64 * 1024
    mbs = 64
    train_loader = distributed_data_generator("data/fineweb10B/fineweb_train_*.bin", batch_size)
    val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))

    probe_n = min(args.probe_seqs_per_rank, val_inputs.size(0))
    probe_inputs = val_inputs[:probe_n]
    probe_targets = val_targets[:probe_n]

    model = GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()
    model.compile(dynamic=False)

    train_steps = FINAL_TRAIN_STEPS
    stop_step = args.stop_step
    val_regular_interval = 125

    # Exact Track 3 #44 parameter initialization
    for name, p in model.named_parameters():
        if "proj" in name:
            p.data.zero_()

    num_blocks = len(model.blocks)
    with torch.no_grad():
        for l_idx, block in enumerate(model.blocks):
            ramp = l_idx / (num_blocks - 1) if num_blocks > 1 else 0.0
            s_l = 1.0 - _DI_FC_ALPHA * ramp
            block.mlp.fc.weight.data.mul_(s_l)

    with torch.no_grad():
        pair_next = None
        for l_idx, block in enumerate(model.blocks):
            if l_idx >= _CGI_PAIR_FROM_LAYER and (l_idx - _CGI_PAIR_FROM_LAYER) % 2 == 1:
                s = pair_next
                pair_next = None
            elif l_idx >= _CGI_PAIR_FROM_LAYER:
                s, pair_next = headmean_antithetic_pair(
                    block.norm1.gains.shape,
                    device=block.norm1.gains.device,
                    layer_idx=l_idx,
                    seed=args.seed,
                )
            else:
                s = (
                    torch.randint(
                        0, 2, block.norm1.gains.shape,
                        device=block.norm1.gains.device, dtype=torch.float32,
                    ) * 2 - 1
                )
            block.norm1.gains.data.copy_((1.0 - _CGI_ALPHA * s).to(block.norm1.gains.dtype))
            block.norm2.gains.data.copy_((1.0 + _CGI_ALPHA * s).to(block.norm2.gains.dtype))

    optimizer1 = AdamW(
        [
            dict(params=[model.embed.weight], lr=0.3),
            dict(params=[model.proj.weight], lr=1 / 320),
        ],
        betas=(0.8, 0.99),
        eps=1e-10,
        weight_decay=0,
        fused=True,
    )
    gain_aux_params = [p for n, p in model.named_parameters() if p.ndim < 2 and n.endswith(".gains")]
    attn_proj_bias_params = [p for n, p in model.named_parameters() if n.endswith(".attn.proj.bias")]
    other_aux_params = [
        p for n, p in model.named_parameters()
        if p.ndim < 2 and not n.endswith(".gains") and not n.endswith(".attn.proj.bias")
    ]
    optimizer3 = Adam(
        [
            dict(params=gain_aux_params, lr=0.01, betas=(0.8, 0.99)),
            dict(params=other_aux_params, lr=0.01, betas=(0.8, 0.997)),
            dict(params=attn_proj_bias_params, lr=0.01, betas=(0.8, 0.9965)),
        ],
        lr=0.01,
        betas=(0.8, 0.99),
        eps=1e-10,
    )
    optimizer2 = Muon(
        [(n, p) for n, p in model.blocks.named_parameters() if p.ndim >= 2],
        lr=MUON_LR,
        mu=MU,
        beta_s=args.beta_s,
        beta_l=args.beta_l,
        beta_r=args.beta_r,
        beta2=args.beta2,
        v_gamma=args.v_gamma,
        cov_gamma=args.cov_gamma,
        s_source=args.s_source,
        bias_correct_h=args.bias_correct_h,
        update_basis_before_step=args.update_basis_before_step,
    )
    # Assign owner rank for every hidden 2D matrix matching Muon.step() sharding
    for index, p in enumerate(optimizer2.param_groups[0]["params"]):
        p.owner = index % world_size
    soap_param_list = [p for p in optimizer2.param_groups[0]["params"] if p in optimizer2.soap_params]

    optimizers = [
        EMA_Nesterov(
            [p for p in model.parameters()],
            [optimizer1, optimizer2, optimizer3],
            lookahead_stepsize=0.3,
            use_scheduled_lookahead_stepsize=True,
            lookahead_ema=0.99,
            prefill_steps=300,
            rest_steps=train_steps - 950,
        )
    ]
    assert set(p for opt in optimizers for group in opt.param_groups for p in group["params"]) == set(model.parameters())

    for opt in optimizers[0].inner_optimizer:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    optimizer1.param_groups[0]["power_c"] = ADAM_EMBED_POWER_C
    optimizer1.param_groups[1]["power_c"] = ADAM_PROJ_POWER_C
    optimizer3.param_groups[0]["power_c"] = ADAM_OTHER_POWER_C
    optimizer3.param_groups[1]["power_c"] = ADAM_OTHER_POWER_C
    optimizer3.param_groups[2]["power_c"] = ADAM_OTHER_POWER_C
    optimizer2.param_groups[0]["power_c"] = MUON_POWER_C

    def set_hparams(step):
        progress = step / FINAL_SCHEDULE_STEPS
        assert 0 <= progress
        mu = _muon_mu_at_step(step, FINAL_TRAIN_STEPS)
        for opt in optimizers[0].inner_optimizer:
            for group in opt.param_groups:
                group["lr"] = _lr(step, group["initial_lr"], group["power_c"], FINAL_LR_POWER)
        for group in optimizer2.param_groups:
            group["mu"] = mu

    for p in model.parameters():
        dist.broadcast(p.detach(), 0)

    if rank == 0:
        (out / "config.json").write_text(json.dumps(dict(
            run_id=args.run_id,
            seed=args.seed,
            beta_s=args.beta_s,
            beta_l=args.beta_l,
            beta_r=args.beta_r,
            beta2=args.beta2,
            v_gamma=args.v_gamma,
            cov_gamma=args.cov_gamma,
            s_source=args.s_source,
            bias_correct_h=args.bias_correct_h,
            update_basis_before_step=args.update_basis_before_step,
            diag_interval=args.diag_interval,
            probe_seqs_per_rank=probe_n,
            train_steps=train_steps,
            stop_step=stop_step,
            world_size=world_size,
            base_record="Track 3 #44 (PR #321, clean-simplified-soaph)",
        ), indent=2))

    logger = LiveTableLogger(enabled=(rank == 0 and not args.no_qualia_tables))
    pbar = tqdm(total=stop_step, desc=args.run_id, unit="step", file=sys.stderr) if (rank == 0 and tqdm is not None) else None

    training_time = 0.0
    best_val = float("inf")
    first_step_le_328 = None
    last_val = float("nan")
    last_val_step = 0
    stop_reason = "completed"

    dist.barrier()
    t0 = time.perf_counter()
    for step in range(train_steps + 1):
        should_validate = (
            step == train_steps
            or step == stop_step
            or (step > 0 and step % val_regular_interval == 0)
            or step in EXTRA_VAL_STEPS
        )
        if should_validate:
            dist.barrier()
            training_time += time.perf_counter() - t0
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
            last_val_step = step
            ref_v = ref_curve.get(step)
            step_ms = 1000.0 * training_time / max(step, 1)

            if not math.isfinite(val):
                stop_reason = "nonfinite_validation_loss"
            elif val >= best_val + 0.25:
                stop_reason = "validation_rise_ge_0.25"
            elif ref_v is not None and val > ref_v + 0.40:
                stop_reason = "validation_gap_gt_0.40"

            if math.isfinite(val):
                best_val = min(best_val, val)
                if val <= 3.28 and first_step_le_328 is None:
                    first_step_le_328 = step

            gap_str = f" vs_ref44:{val - ref_v:+.5f}" if (ref_v is not None and math.isfinite(val)) else ""
            print0(
                f"step:{step}/{train_steps} val_loss:{val:.5f}{gap_str} "
                f"train_time:{training_time:.3f}s step_avg:{step_ms:.2f}ms",
                console=True,
            )

            if rank == 0:
                with (out / "validation.jsonl").open("a") as f:
                    print(json.dumps(dict(
                        step=step,
                        val_loss=val if math.isfinite(val) else None,
                        ref44_val_loss=ref_v,
                        delta_vs_ref44=(val - ref_v) if (ref_v is not None and math.isfinite(val)) else None,
                        train_seconds=training_time,
                        step_ms=step_ms,
                        stop_reason=stop_reason if stop_reason != "completed" else None,
                    )), file=f)
                if math.isfinite(val):
                    logger.write(
                        logger.val_tbl,
                        dict(
                            run_id=args.run_id,
                            beta_s=float(args.beta_s),
                            beta_l=float(args.beta_l),
                            beta_r=float(args.beta_r),
                            v_gamma=float(args.v_gamma),
                            s_source=args.s_source,
                            step=int(step),
                            val_loss=val,
                            val_minus_ref44=float(val - ref_v) if ref_v is not None else None,
                            train_seconds=float(training_time),
                            step_ms=float(step_ms),
                        ),
                        row_id=f"{args.run_id}:step-{step}",
                    )

            model.train()
            dist.barrier()
            t0 = time.perf_counter()

        if step >= stop_step or stop_reason != "completed":
            break

        # --------------- TRAINING SECTION -----------------
        step_t0 = time.perf_counter()
        inputs, targets = next(train_loader)
        assert len(inputs) % mbs == 0
        optimizers[0].nesterov_step()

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

        # Exclude diagnostic probe overhead from wall-clock training_time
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
        optimizer2.collect_diag = run_diag_now
        for opt in optimizers:
            opt.step()
        optimizer2.collect_diag = False
        model.zero_grad(set_to_none=True)

        train_loss_val = float(batch_loss.item() / batch_size)
        if pbar is not None:
            pbar.update(1)
            if step_1idx % 25 == 0:
                pbar.set_postfix(loss=f"{train_loss_val:.3f}", lr=f"{optimizer2.param_groups[0]['lr']:.4f}")

        if run_diag_now:
            gathered = [None] * world_size if rank == 0 else None
            dist.gather_object(optimizer2.last_matrix_diagnostics, gathered, dst=0)
            if rank == 0:
                all_records = sorted(
                    (r for shard in gathered for r in shard),
                    key=lambda r: r["name"],
                )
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
                    mu=float(optimizer2.param_groups[0]["mu"]),
                    step_ms=float(step_dt_ms),
                )
                with (out / "diagnostics.jsonl").open("a") as f:
                    print(json.dumps(summary), file=f)
                logger.write(
                    logger.diag_tbl,
                    summary,
                    row_id=f"{args.run_id}:step-{step_1idx}",
                )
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
            # Lightweight training-loss curve log between full diagnostic snapshots
            with (out / "train_loss.jsonl").open("a") as f:
                print(json.dumps(dict(
                    step=step_1idx,
                    train_loss=train_loss_val,
                    lr=float(optimizer2.param_groups[0]["lr"]),
                    mu=float(optimizer2.param_groups[0]["mu"]),
                )), file=f)

    if pbar is not None:
        pbar.close()

    if rank == 0:
        ref_final = ref_curve.get(last_val_step)
        result = dict(
            run_id=args.run_id,
            seed=args.seed,
            beta_s=float(args.beta_s),
            beta_l=float(args.beta_l),
            beta_r=float(args.beta_r),
            beta2=float(args.beta2),
            v_gamma=float(args.v_gamma),
            cov_gamma=float(args.cov_gamma),
            s_source=args.s_source,
            bias_correct_h=bool(args.bias_correct_h),
            update_basis_before_step=bool(args.update_basis_before_step),
            step=last_val_step,
            final_val_loss=last_val if math.isfinite(last_val) else None,
            best_val_loss=best_val if math.isfinite(best_val) else None,
            first_step_le_328=first_step_le_328,
            delta_vs_ref44=(last_val - ref_final) if (ref_final is not None and math.isfinite(last_val)) else None,
            training_seconds=float(training_time),
            stop_reason=stop_reason,
            world_size=world_size,
        )
        (out / "result.json").write_text(json.dumps(result, indent=2))
        print0(f"FINAL RESULT: {json.dumps(result)}", console=True)
        if math.isfinite(last_val):
            logger.write(
                logger.summary_tbl,
                dict(
                    run_id=args.run_id,
                    beta_s=float(args.beta_s),
                    beta_l=float(args.beta_l),
                    beta_r=float(args.beta_r),
                    v_gamma=float(args.v_gamma),
                    s_source=args.s_source,
                    steps=int(last_val_step),
                    final_val_loss=float(last_val),
                    first_step_le_328=int(first_step_le_328) if first_step_le_328 is not None else None,
                    delta_vs_ref44=float(last_val - ref_final) if ref_final is not None else None,
                    train_seconds=float(training_time),
                    stop_reason=stop_reason,
                    world_size=int(world_size),
                ),
                row_id=args.run_id,
            )
    logger.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
