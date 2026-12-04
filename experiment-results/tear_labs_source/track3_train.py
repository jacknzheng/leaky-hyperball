"""Modded-NanoGPT Track 3 Optimization Benchmark runner.

Faithful to Konstantin Mishchenko's PR #323 baseline (records/track_3_optimization/train_gpt_simple.py):
  - Exact GPT architecture (12L, d=768, 6H, half-truncate RoPE, QK-norm, ReLU^2, bias=True, softcap 15)
  - Exact FineWeb-10B dataloader (batch_size=524,288 tok/step, val_tokens=10,485,760)
  - Exact PR #323 hyperparameters (AdamW 0.7/0.004/0.015 wd=0.001, Muon lr=0.025 wd=0.05, cooldown_frac=0.7)
  - Exact 12-step Newton-Schulz Muon

Supports controlled Track-3-compliant arms:
  - mode=baseline:     unmodified PR #323 baseline (3250 steps -> ~3.2787 val_loss)
  - mode=vn:           PR #323 + centered all-layer Von Neumann entropy aux loss
  - mode=actwhiten:    PR #323 + activation-covariance right-preconditioned Muon (Newton-Muon style)
  - mode=actwhiten_vn: PR #323 + BOTH activation-covariance right-preconditioning and centered all-layer VN
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist

from vn_reg import lambda_schedule, vn_spectral_loss_multi


########################################
#              Dataloader              #
########################################

def _load_data_shard(file: Path) -> Tensor:
    header = torch.from_file(str(file), False, 256, dtype=torch.int32)
    assert header[0] == 20240520, f"magic number mismatch in {file}"
    assert header[1] == 1, f"unsupported version in {file}"
    num_tokens = int(header[2])
    with file.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=True)
        f.seek(256 * 4)
        nbytes = f.readinto(tokens.numpy())
        assert nbytes == 2 * num_tokens, f"token count mismatch in {file}"
    return tokens


def distributed_data_generator(data_dir: Path, filename_pattern: str, batch_size: int, seq_len: int = 1024):
    files = sorted(data_dir.glob(filename_pattern))
    assert len(files) > 0, f"No files matching {data_dir / filename_pattern}"
    assert batch_size % dist.get_world_size() == 0
    local_batch_size = batch_size // dist.get_world_size()
    file_iter = iter(files)
    tokens, pos = _load_data_shard(next(file_iter)), 0
    while True:
        if pos + batch_size + 1 >= len(tokens):
            tokens, pos = _load_data_shard(next(file_iter)), 0
        buf = tokens[pos + dist.get_rank() * local_batch_size :][: local_batch_size + 1]
        inputs = buf[:-1].to(device="cuda", dtype=torch.int32, non_blocking=True)
        targets = buf[1:].to(device="cuda", dtype=torch.int64, non_blocking=True)
        pos += batch_size
        yield inputs.view(-1, seq_len), targets.view(-1, seq_len)


@torch.compiler.disable
@torch.no_grad()
def accum_xtx_(x: Tensor, accum: Tensor, count: Tensor, center: bool = False):
    x = x.detach().flatten(0, -2).float()
    if center:
        x = x - x.mean(dim=0, keepdim=True)
    if accum.ndim == 2:
        accum.add_(x.T @ x, alpha=1.0 / x.size(0))
    else:
        n, d = x.size(0), accum.size(-1)
        x = x.reshape(n, 4, d).permute(1, 2, 0)
        accum.add_(torch.bmm(x, x.mT), alpha=1.0 / n)
    count.add_(1)


########################################
#             Architecture             #
#   (100% identical to train_gpt_simple) #
########################################

class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, (x.size(-1),), weight=self.gains.type_as(x))


@torch.compiler.disable
@torch.no_grad()
def _wn_collect_hook(module: "WhitenNorm", inputs, output) -> None:
    x = inputs[0].detach()
    u = F.rms_norm(x, (x.size(-1),), weight=module.gains.detach().type_as(x))
    flat = u.reshape(-1, u.size(-1)).float()
    n = flat.size(0)
    if n > 4096:
        stride = n // 4096
        flat = flat[::stride][:4096]
    module.cov_accum.add_(flat.T @ flat, alpha=1.0 / float(flat.size(0)))
    module.cov_count.add_(1.0)


class WhitenNorm(nn.Module):
    """RMSNorm + learnable (or fixed) lagging-EMA activation whitening M_t = (1-a)I + a*P_t."""

    def __init__(
        self,
        dim: int,
        init_alpha: float = 0.5,
        fixed_alpha: bool = False,
        power: float = 0.25,
        damping: float = 0.2,
        ema_alpha: float = 0.05,
    ):
        super().__init__()
        self.dim = dim
        self.power = power
        self.damping = damping
        self.ema_alpha = ema_alpha
        self.fixed_alpha = fixed_alpha
        self.gains = nn.Parameter(torch.ones(dim))
        if fixed_alpha:
            self.register_buffer("fixed_a", torch.tensor(float(init_alpha), dtype=torch.float32))
            self.logit_alpha = None
        else:
            init_a = min(max(init_alpha, 1e-3), 1.0 - 1e-3)
            self.logit_alpha = nn.Parameter(torch.tensor(math.log(init_a / (1.0 - init_a)), dtype=torch.float32))
            self.fixed_a = None

        self.register_buffer("P", torch.eye(dim, dtype=torch.float32))
        self.register_buffer("P_bf16", torch.eye(dim, dtype=torch.bfloat16))
        self.register_buffer("cov_ema", torch.eye(dim, dtype=torch.float32))
        self.register_buffer("cov_accum", torch.zeros(dim, dim, dtype=torch.float32), persistent=False)
        self.register_buffer("cov_count", torch.zeros((), dtype=torch.float32), persistent=False)
        self._has_ema = False

    def alpha_val(self) -> float:
        if self.fixed_alpha:
            return float(self.fixed_a.item())
        return float(torch.sigmoid(self.logit_alpha.detach()).item())

    def forward(self, x: Tensor) -> Tensor:
        u = F.rms_norm(x, (x.size(-1),), weight=self.gains.type_as(x))
        w_u = F.linear(u, self.P_bf16 if u.dtype == torch.bfloat16 else self.P.to(u.dtype))
        if self.fixed_alpha:
            a = self.fixed_a.to(u.dtype)
        else:
            a = torch.sigmoid(self.logit_alpha).to(u.dtype)
        return (1.0 - a) * u + a * w_u

    @torch.no_grad()
    def refresh_and_compensate(
        self,
        downstream_linears: List[nn.Linear],
        compensate: bool = True,
        muon_opt: Optional[torch.optim.Optimizer] = None,
    ) -> None:
        dist.all_reduce(self.cov_accum, op=dist.ReduceOp.SUM)
        dist.all_reduce(self.cov_count, op=dist.ReduceOp.SUM)
        cnt = float(self.cov_count.item())
        if cnt <= 0.0:
            return
        cur_cov = self.cov_accum / cnt
        cur_cov = 0.5 * (cur_cov + cur_cov.T)
        if not self._has_ema:
            self.cov_ema.copy_(cur_cov)
            self._has_ema = True
        else:
            self.cov_ema.lerp_(cur_cov, self.ema_alpha)
        self.cov_accum.zero_()
        self.cov_count.zero_()

        d = self.dim
        tr_in = float(self.cov_ema.diagonal().sum().item())
        reg = (tr_in / d) * self.damping + 1e-6
        sym = self.cov_ema.clone()
        sym.diagonal().add_(reg)
        evals, evecs = torch.linalg.eigh(sym)
        inv_pow = evals.clamp_min(1e-7).pow(-self.power)
        P_raw = (evecs * inv_pow.unsqueeze(0)) @ evecs.T
        P_raw = 0.5 * (P_raw + P_raw.T)

        tr_out = float((P_raw * (self.cov_ema @ P_raw)).sum().item())
        scale = math.sqrt(max(tr_in, 1e-8) / max(tr_out, 1e-8))
        P_new = P_raw * scale

        a = self.alpha_val()
        eye = torch.eye(d, device=self.P.device, dtype=torch.float32)
        M_old = (1.0 - a) * eye + a * self.P
        M_new = (1.0 - a) * eye + a * P_new

        self.P.copy_(P_new)
        self.P_bf16.copy_(P_new.to(torch.bfloat16))

        if compensate and downstream_linears:
            T_w = torch.linalg.solve(M_new, M_old).T  # M_old @ M_new^(-1)
            T_g = torch.linalg.solve(M_old, M_new).T  # M_old^(-1) @ M_new
            for lin in downstream_linears:
                w = lin.weight.data
                w.copy_((w.float() @ T_w).to(w.dtype))
                if muon_opt is not None and lin.weight in muon_opt.state:
                    st = muon_opt.state[lin.weight]
                    if "momentum" in st:
                        mb = st["momentum"]
                        mb.copy_((mb.float() @ T_g).to(mb.dtype))


class Linear(nn.Linear):
    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))


class Rotary(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim // 4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim // 4)]))

    def forward(self, x_BTHD: Tensor) -> Tensor:
        pos = torch.arange(x_BTHD.size(1), dtype=torch.float32, device=x_BTHD.device)
        theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
        cos, sin = theta.cos(), theta.sin()
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim: int = 128, alloc_precond: bool = False):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, hdim)
        self.v = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)
        self.rotary = Rotary(head_dim)
        if alloc_precond:
            self.register_buffer("qkv_xtx", torch.zeros(dim, dim, dtype=torch.float32), persistent=False)
            self.register_buffer("qkv_count", torch.zeros((), dtype=torch.float32), persistent=False)
            self.register_buffer("o_xtx", torch.zeros(hdim, hdim, dtype=torch.float32), persistent=False)
            self.register_buffer("o_count", torch.zeros((), dtype=torch.float32), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=0.12, is_causal=True
        ).transpose(1, 2)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, dim: int, alloc_precond: bool = False):
        super().__init__()
        hdim = 4 * dim
        self.fc = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)
        if alloc_precond:
            self.register_buffer("fc_xtx", torch.zeros(dim, dim, dtype=torch.float32), persistent=False)
            self.register_buffer("fc_count", torch.zeros((), dtype=torch.float32), persistent=False)
            self.register_buffer("proj_xtx", torch.zeros(4, dim, dim, dtype=torch.float32), persistent=False)
            self.register_buffer("proj_count", torch.zeros((), dtype=torch.float32), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc(x)
        x = x.relu().square()
        x = self.proj(x)
        return x


class Block(nn.Module):
    def __init__(self, dim: int, alloc_precond: bool = False, wn_cfg: Optional[Dict[str, Any]] = None):
        super().__init__()
        self.attn = CausalSelfAttention(dim, alloc_precond=alloc_precond)
        self.mlp = MLP(dim, alloc_precond=alloc_precond)
        if wn_cfg is not None:
            self.norm1: nn.Module = WhitenNorm(dim, **wn_cfg)
            self.norm2: nn.Module = WhitenNorm(dim, **wn_cfg)
        else:
            self.norm1 = RMSNorm(dim)
            self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_layers: int,
        model_dim: int,
        alloc_precond: bool = False,
        wn_cfg: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.use_whitennorm = wn_cfg is not None
        self.embed = nn.Embedding(vocab_size, model_dim).bfloat16()
        self.blocks = nn.ModuleList([Block(model_dim, alloc_precond=alloc_precond, wn_cfg=wn_cfg) for _ in range(num_layers)])
        self.proj = Linear(model_dim, vocab_size)
        self.norm1 = RMSNorm(model_dim)
        self.norm2 = RMSNorm(model_dim)

    def enable_wn_hooks(self):
        hooks = []
        for blk in self.blocks:
            if isinstance(blk.norm1, WhitenNorm):
                hooks.append(blk.norm1.register_forward_hook(_wn_collect_hook))
            if isinstance(blk.norm2, WhitenNorm):
                hooks.append(blk.norm2.register_forward_hook(_wn_collect_hook))
        return hooks

    def refresh_whitennorms(self, compensate: bool = True, muon_opt: Optional[torch.optim.Optimizer] = None):
        if not self.use_whitennorm:
            return
        for blk in self.blocks:
            if isinstance(blk.norm1, WhitenNorm):
                blk.norm1.refresh_and_compensate([blk.attn.q, blk.attn.k, blk.attn.v], compensate=compensate, muon_opt=muon_opt)
            if isinstance(blk.norm2, WhitenNorm):
                blk.norm2.refresh_and_compensate([blk.mlp.fc], compensate=compensate, muon_opt=muon_opt)

    def wn_alpha_summary(self) -> Dict[str, Any]:
        if not self.use_whitennorm:
            return {}
        a_attn = [blk.norm1.alpha_val() for blk in self.blocks if isinstance(blk.norm1, WhitenNorm)]
        a_mlp = [blk.norm2.alpha_val() for blk in self.blocks if isinstance(blk.norm2, WhitenNorm)]
        return {
            "alpha_attn_mean": round(sum(a_attn) / len(a_attn), 4),
            "alpha_mlp_mean": round(sum(a_mlp) / len(a_mlp), 4),
            "alpha_attn_layers": [round(v, 4) for v in a_attn],
            "alpha_mlp_layers": [round(v, 4) for v in a_mlp],
        }

    def forward(self, inputs: Tensor, targets: Tensor, return_acts: bool = False):
        x = self.norm1(self.embed(inputs))
        acts: Optional[List[Tensor]] = [] if return_acts else None
        for block in self.blocks:
            x = block(x)
            if acts is not None:
                acts.append(x)
        logits = self.proj(self.norm2(x)).float()
        logits = 15 * logits * (logits.square() + 15**2).rsqrt()
        loss = F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")
        if return_acts:
            return loss, acts
        return loss


def attach_precond_stats(model: GPT):
    for block in model.blocks:
        a, m = block.attn, block.mlp
        qkv = dict(accum=a.qkv_xtx, count=a.qkv_count)
        for mod, ref in (
            (a.q, qkv),
            (a.k, qkv),
            (a.v, qkv),
            (a.proj, dict(accum=a.o_xtx, count=a.o_count)),
            (m.fc, dict(accum=m.fc_xtx, count=m.fc_count)),
            (m.proj, dict(accum=m.proj_xtx, count=m.proj_count)),
        ):
            mod.weight._stats_ref = ref


@torch.compiler.disable
def _precond_stat_hook_raw(module, inputs, output):
    ref = module.weight._stats_ref
    accum_xtx_(inputs[0], ref["accum"], ref["count"], center=False)


@torch.compiler.disable
def _precond_stat_hook_centered(module, inputs, output):
    ref = module.weight._stats_ref
    accum_xtx_(inputs[0], ref["accum"], ref["count"], center=True)


def enable_precond_hooks(model: GPT, center: bool = False):
    hook_fn = _precond_stat_hook_centered if center else _precond_stat_hook_raw
    return [
        m.register_forward_hook(hook_fn)
        for b in model.blocks
        for m in (b.attn.q, b.attn.proj, b.mlp.fc, b.mlp.proj)
    ]


########################################
#              Optimizer               #
########################################

def zeropower_via_newtonschulz5(G: Tensor) -> Tensor:
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    a, b, c = 2, -1.5, 0.5
    for _ in range(12):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


@torch.compile
def muon_update(grad: Tensor, momentum: Tensor, mu: float = 0.95, nesterov: bool = True) -> Tensor:
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu) if nesterov else momentum
    update = zeropower_via_newtonschulz5(update)
    update *= max(1, grad.size(-2) / grad.size(-1)) ** 0.5
    return update


class Muon(torch.optim.Optimizer):
    """Exact Track 3 Muon with optional activation-covariance right-preconditioning."""

    def __init__(
        self,
        params,
        lr: float = 0.025,
        weight_decay: float = 0.05,
        mu: float = 0.95,
        refresh_interval: int = 32,
        ema_alpha: float = 0.05,
        damping: float = 0.2,
        precond_power: float = 1.0,
        left_power: float = 0.0,
        right_grad_power: float = 0.0,
    ):
        assert isinstance(params, list) and len(params) >= 1
        if isinstance(params[0], torch.nn.Parameter):
            params = sorted(params, key=lambda x: x.size(), reverse=True)
        else:
            params = [
                dict(group, params=sorted(list(group["params"]), key=lambda x: x.size(), reverse=True))
                for group in params
            ]
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu)
        super().__init__(params, defaults)
        self.global_step = 0
        self.refresh_interval = refresh_interval
        self.ema_alpha = ema_alpha
        self.damping = damping
        self.precond_power = precond_power
        self.left_power = left_power
        self.right_grad_power = right_grad_power
        self._precond_attached = False
        self._precond_has_inv = False
        self._precond_stats: List[Dict[str, Any]] = []
        self._precond_K = None
        self._precond_cov = None
        self._precond_count = None
        self._precond_matrix_count = None
        self._precond_matrix_count_clamped = None
        self._precond_matrix_stat_idx = None
        self._precond_alpha = None
        self._left_has_inv = False
        self._right_grad_has_inv = False

    @staticmethod
    def _eye_(x: Tensor, value: float):
        x.zero_()
        x.diagonal(dim1=-2, dim2=-1).fill_(value)

    @torch.no_grad()
    def attach_preconditioner(self):
        self._precond_attached = True
        stats = {}
        for group in self.param_groups:
            for p in group["params"]:
                ref = getattr(p, "_stats_ref", None)
                assert ref is not None, f"Missing preconditioner stats for {tuple(p.shape)}"
                key = id(ref["accum"])
                if key not in stats:
                    stats[key] = dict(accum=ref["accum"], count=ref["count"])
                self.state[p]["precond"] = stats[key]
        self._precond_stats = list(stats.values())
        d = self._precond_stats[0]["accum"].size(-1)
        n_by_stat = [s["accum"].numel() // (d * d) for s in self._precond_stats]
        n = sum(n_by_stat)
        device = self._precond_stats[0]["accum"].device
        self._precond_K = torch.empty(n, d, d, device=device)
        self._precond_cov = torch.empty_like(self._precond_K)
        self._precond_count = torch.empty(len(self._precond_stats), device=device)
        self._precond_matrix_count = torch.empty(n, device=device)
        self._precond_matrix_count_clamped = torch.empty(n, device=device)
        self._precond_matrix_stat_idx = torch.repeat_interleave(
            torch.arange(len(self._precond_stats), device=device),
            torch.tensor(n_by_stat, device=device),
        )
        self._precond_alpha = torch.empty(n, 1, 1, device=device)
        i = 0
        for s, stat_n in zip(self._precond_stats, n_by_stat):
            s["n"] = stat_n
            s["cov"] = self._precond_cov[i : i + stat_n].reshape_as(s["accum"])
            s["inv"] = self._precond_K[i : i + stat_n].reshape_as(s["accum"])
            self._eye_(s["cov"], 0.001)
            self._eye_(s["inv"], 1.0)
            s["accum"].zero_()
            s["count"].zero_()
            i += stat_n

    def precond_flag_for_step(self, step: int) -> bool:
        return self._precond_attached and (int(step) + 1) % self.refresh_interval == 0

    @torch.no_grad()
    def _refresh_preconditioner(self):
        K, d, i = self._precond_K, self._precond_K.size(-1), 0
        for j, s in enumerate(self._precond_stats):
            n = s["n"]
            K[i : i + n].copy_(s["accum"].reshape(n, d, d))
            self._precond_count[j].copy_(s["count"])
            i += n
        dist.all_reduce(K, op=dist.ReduceOp.SUM)
        dist.all_reduce(self._precond_count, op=dist.ReduceOp.SUM)

        torch.index_select(self._precond_count, 0, self._precond_matrix_stat_idx, out=self._precond_matrix_count)
        self._precond_matrix_count_clamped.copy_(self._precond_matrix_count).clamp_min_(1)
        K.div_(self._precond_matrix_count_clamped.view(-1, 1, 1))
        self._precond_alpha.copy_(self._precond_matrix_count.gt(0).view(-1, 1, 1)).mul_(self.ema_alpha)
        self._precond_cov.lerp_(K, self._precond_alpha)

        diag = self._precond_cov.diagonal(dim1=-2, dim2=-1)
        reg = (diag.sum(-1) / d * self.damping + 1e-8).unsqueeze(-1)
        diag.add_(reg)
        if abs(self.precond_power - 1.0) < 1e-6:
            L, info = torch.linalg.cholesky_ex(self._precond_cov, upper=False, check_errors=False)
            diag.sub_(reg)
            torch.cholesky_inverse(L, upper=False, out=K)
            if info.any():
                self._eye_(K[info != 0], 1.0)
        else:
            sym = 0.5 * (self._precond_cov + self._precond_cov.mT)
            diag.sub_(reg)
            evals, evecs = torch.linalg.eigh(sym)
            inv_pow = evals.clamp_min(1e-8).pow(-self.precond_power)
            K.copy_(torch.bmm(evecs * inv_pow.unsqueeze(-2), evecs.mT))

        for s in self._precond_stats:
            s["accum"].zero_()
            s["count"].zero_()
        self._precond_has_inv = True

    @torch.no_grad()
    def _precondition_grads(self):
        if not self._precond_has_inv:
            return
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                if grad is not p.grad:
                    p.grad = grad
                inv = self.state[p]["precond"]["inv"]
                if inv.ndim == 3:
                    d = inv.size(-1)
                    g = grad.view(grad.size(0), 4, d).permute(1, 0, 2)
                    p.grad.copy_(torch.bmm(g, inv).permute(1, 0, 2).reshape_as(p.grad))
                else:
                    p.grad.copy_(grad @ inv)

    @torch.no_grad()
    def _update_and_apply_left_precond(self, refresh: bool):
        if self.left_power <= 0.0:
            return
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                if grad is not p.grad:
                    p.grad = grad
                state = self.state[p]
                rows, cols = grad.shape
                if "left_cov" not in state:
                    if rows > cols and rows % cols == 0:
                        n_blk = rows // cols
                        d = cols
                        state["left_cov"] = torch.eye(d, device=grad.device, dtype=torch.float32).unsqueeze(0).repeat(n_blk, 1, 1) * (1.0 / d)
                        state["left_inv"] = torch.eye(d, device=grad.device, dtype=torch.float32).unsqueeze(0).repeat(n_blk, 1, 1)
                    else:
                        d = rows
                        state["left_cov"] = torch.eye(d, device=grad.device, dtype=torch.float32) * (1.0 / d)
                        state["left_inv"] = torch.eye(d, device=grad.device, dtype=torch.float32)
                lcov = state["left_cov"]
                # Unit-Frobenius-normalized gradient outer product (scale-invariant across cooldown)
                gn = grad / (grad.norm() + 1e-8)
                if lcov.ndim == 3:
                    n_blk, d, _ = lcov.shape
                    gb = gn.view(n_blk, d, cols)
                    cur = torch.bmm(gb, gb.mT) * float(n_blk)
                else:
                    cur = gn @ gn.T
                lcov.lerp_(cur, self.ema_alpha)

                if refresh:
                    d = lcov.size(-1)
                    sym = 0.5 * (lcov + lcov.mT)
                    diag = sym.diagonal(dim1=-2, dim2=-1)
                    reg = (diag.sum(-1) / d * self.damping + 1e-8).unsqueeze(-1)
                    diag.add_(reg)
                    evals, evecs = torch.linalg.eigh(sym)
                    inv_pow = evals.clamp_min(1e-8).pow(-self.left_power)
                    if lcov.ndim == 3:
                        state["left_inv"].copy_(torch.bmm(evecs * inv_pow.unsqueeze(-2), evecs.mT))
                    else:
                        state["left_inv"].copy_((evecs * inv_pow.unsqueeze(-2)) @ evecs.T)

        if refresh:
            self._left_has_inv = True
        if not self._left_has_inv:
            return
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                linv = self.state[p]["left_inv"]
                if linv.ndim == 3:
                    n_blk, d, _ = linv.shape
                    gb = grad.view(n_blk, d, grad.size(1))
                    p.grad.copy_(torch.bmm(linv, gb).reshape_as(p.grad))
                else:
                    p.grad.copy_(linv @ grad)

    @torch.no_grad()
    def _update_and_apply_right_grad_precond(self, refresh: bool):
        """Shampoo right factor R = EMA(G_hat^T G_hat) for apples-to-apples control vs activation cov A."""
        if self.right_grad_power <= 0.0:
            return
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                if grad is not p.grad:
                    p.grad = grad
                state = self.state[p]
                rows, cols = grad.shape
                if "right_cov" not in state:
                    if cols > rows and cols % rows == 0:
                        n_blk = cols // rows
                        d = rows
                        state["right_cov"] = torch.eye(d, device=grad.device, dtype=torch.float32).unsqueeze(0).repeat(n_blk, 1, 1) * (1.0 / d)
                        state["right_inv"] = torch.eye(d, device=grad.device, dtype=torch.float32).unsqueeze(0).repeat(n_blk, 1, 1)
                    else:
                        d = cols
                        state["right_cov"] = torch.eye(d, device=grad.device, dtype=torch.float32) * (1.0 / d)
                        state["right_inv"] = torch.eye(d, device=grad.device, dtype=torch.float32)
                rcov = state["right_cov"]
                gn = grad / (grad.norm() + 1e-8)
                if rcov.ndim == 3:
                    n_blk, d, _ = rcov.shape
                    gb = gn.view(rows, n_blk, d).permute(1, 0, 2)  # (n_blk, rows, d)
                    cur = torch.bmm(gb.mT, gb) * float(n_blk)
                else:
                    cur = gn.T @ gn
                rcov.lerp_(cur, self.ema_alpha)

                if refresh:
                    d = rcov.size(-1)
                    sym = 0.5 * (rcov + rcov.mT)
                    diag = sym.diagonal(dim1=-2, dim2=-1)
                    reg = (diag.sum(-1) / d * self.damping + 1e-8).unsqueeze(-1)
                    diag.add_(reg)
                    evals, evecs = torch.linalg.eigh(sym)
                    inv_pow = evals.clamp_min(1e-8).pow(-self.right_grad_power)
                    if rcov.ndim == 3:
                        state["right_inv"].copy_(torch.bmm(evecs * inv_pow.unsqueeze(-2), evecs.mT))
                    else:
                        state["right_inv"].copy_((evecs * inv_pow.unsqueeze(-2)) @ evecs.T)

        if refresh:
            self._right_grad_has_inv = True
        if not self._right_grad_has_inv:
            return
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                rinv = self.state[p]["right_inv"]
                if rinv.ndim == 3:
                    n_blk, d, _ = rinv.shape
                    gb = grad.view(grad.size(0), n_blk, d).permute(1, 0, 2)
                    p.grad.copy_(torch.bmm(gb, rinv).permute(1, 0, 2).reshape_as(p.grad))
                else:
                    p.grad.copy_(grad @ rinv)

    @torch.no_grad()
    def step(self):
        do_refresh = self._precond_attached and self.precond_flag_for_step(self.global_step)
        if do_refresh:
            self._refresh_preconditioner()
        do_g_refresh = (self.global_step + 1) % self.refresh_interval == 0
        if self.left_power > 0.0:
            self._update_and_apply_left_precond(refresh=do_g_refresh)
        if self.right_grad_power > 0.0:
            self._update_and_apply_right_grad_precond(refresh=do_g_refresh)
        if self._precond_attached:
            self._precondition_grads()

        world_size = dist.get_world_size()
        rank = dist.get_rank()
        for group in self.param_groups:
            params = group["params"]
            params_pad = params + [torch.empty_like(params[-1])] * (world_size - len(params) % world_size)
            for base_i in range(0, len(params), world_size):
                if base_i + rank < len(params):
                    p = params[base_i + rank]
                    state = self.state[p]
                    if "momentum" not in state:
                        state["momentum"] = torch.zeros_like(p)
                    update = muon_update(p.grad, state["momentum"], mu=group["mu"])
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(update, alpha=-group["lr"])
                dist.all_gather(params_pad[base_i : base_i + world_size], params_pad[base_i + rank])
        self.global_step += 1


########################################
#                Main                  #
########################################

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--data-dir", type=str, default="/data/fineweb10B")
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--mode", type=str, default="baseline", choices=["baseline", "vn", "actwhiten", "actwhiten_vn", "whitennorm", "shampoo_muon"])
    p.add_argument("--train-steps", type=int, default=3250)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--muon-lr", type=float, default=0.025)
    p.add_argument("--muon-wd", type=float, default=0.05)
    p.add_argument("--cooldown-frac", type=float, default=0.7)
    # VN aux params
    p.add_argument("--vn-mode", type=str, default="vn", choices=["vn", "renyi2"])
    p.add_argument("--vn-lambda", type=float, default=5e-3)
    p.add_argument("--vn-schedule", type=str, default="cosine_decay", choices=["constant", "cosine_decay", "linear_decay", "lr_squared"])
    p.add_argument("--vn-decay-frac", type=float, default=0.20)
    p.add_argument("--vn-center", action="store_true", default=True)
    p.add_argument("--vn-subsample", type=int, default=4096)
    # Activation-covariance precond params
    p.add_argument("--refresh-interval", type=int, default=32)
    p.add_argument("--precond-ema", type=float, default=0.05)
    p.add_argument("--precond-damping", type=float, default=0.2)
    p.add_argument("--precond-power", type=float, default=1.0)
    p.add_argument("--left-power", type=float, default=0.0)
    p.add_argument("--right-grad-power", type=float, default=0.0)
    p.add_argument("--per-module-lr", action="store_true", default=False)
    p.add_argument("--precond-center", action="store_true", default=False)
    # WhitenNorm architecture params
    p.add_argument("--wn-init-alpha", type=float, default=0.5)
    p.add_argument("--wn-fixed-alpha", action="store_true", default=False)
    p.add_argument("--wn-alpha-lr", type=float, default=0.05)
    p.add_argument("--wn-power", type=float, default=0.25)
    p.add_argument("--wn-compensate", action="store_true", default=True)
    p.add_argument("--wn-freeze-frac", type=float, default=0.85)
    return p.parse_args()


def main():
    args = parse_args()

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    dist.barrier()
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    assert 8 % world_size == 0

    def print0(s: str):
        if rank == 0:
            print(s, flush=True)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    data_dir = Path(args.data_dir)
    val_tokens = 20 * 524288
    batch_size = 8 * 64 * 1024  # 524,288 tokens/step
    local_batch_size = batch_size // world_size
    mbs = 64

    val_inputs, val_targets = next(distributed_data_generator(data_dir, "fineweb_val_*.bin", val_tokens))

    use_precond = args.mode in ("actwhiten", "actwhiten_vn")
    use_vn = args.mode in ("vn", "actwhiten_vn")
    use_wn = args.mode == "whitennorm"
    wn_cfg = (
        dict(
            init_alpha=args.wn_init_alpha,
            fixed_alpha=args.wn_fixed_alpha,
            power=args.wn_power,
            damping=args.precond_damping,
            ema_alpha=args.precond_ema,
        )
        if use_wn
        else None
    )

    model = GPT(vocab_size=50304, num_layers=12, model_dim=768, alloc_precond=use_precond, wn_cfg=wn_cfg).cuda()
    if use_precond:
        attach_precond_stats(model)

    # Exact PR #323 parameter initialization
    for name, p in model.named_parameters():
        w = p.data
        if name.endswith("weight"):
            if "proj" in name:
                w.zero_()
            elif "embed" in name:
                w.normal_()
            else:
                w.normal_(std=0.33**0.5 / w.size(-1) ** 0.5)
        elif name.endswith("bias"):
            w.zero_()
        elif name.endswith("gains"):
            w.normal_(mean=1, std=0)
        elif name.endswith("logit_alpha"):
            pass
        else:
            raise Exception(f"Uninitialized parameter: {name}")

    for p in model.parameters():
        dist.broadcast(p.detach(), 0)

    model.compile(dynamic=False)

    # Exact PR #323 optimizers
    wn_alpha_p = [p for n, p in model.named_parameters() if n.endswith("logit_alpha")]
    other_1d = [p for n, p in model.named_parameters() if p.ndim < 2 and not n.endswith("logit_alpha")]
    adam_groups = [
        dict(params=[model.embed.weight], lr=0.7),
        dict(params=[model.proj.weight], lr=0.004),
        dict(params=other_1d, lr=0.015),
    ]
    if wn_alpha_p:
        adam_groups.append(dict(params=wn_alpha_p, lr=args.wn_alpha_lr, weight_decay=0.0))
    optimizer1 = AdamW(
        adam_groups,
        betas=(0.8, 0.95),
        eps=1e-10,
        weight_decay=0.001,
        fused=True,
    )
    if args.per_module_lr:
        named_bp = [(n, p) for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim >= 2]
        qkv_p = [p for n, p in named_bp if n.endswith((".attn.q.weight", ".attn.k.weight", ".attn.v.weight"))]
        o_p = [p for n, p in named_bp if n.endswith(".attn.proj.weight")]
        fc_p = [p for n, p in named_bp if n.endswith(".mlp.fc.weight")]
        mp_p = [p for n, p in named_bp if n.endswith(".mlp.proj.weight")]
        muon_groups = [
            dict(params=qkv_p, lr=args.muon_lr * 0.80, weight_decay=args.muon_wd),
            dict(params=o_p, lr=args.muon_lr * 1.00, weight_decay=args.muon_wd),
            dict(params=fc_p, lr=args.muon_lr * 1.20, weight_decay=args.muon_wd),
            dict(params=mp_p, lr=args.muon_lr * 1.20, weight_decay=args.muon_wd),
        ]
    else:
        muon_groups = [p for p in model.blocks.parameters() if p.ndim >= 2]

    optimizer2 = Muon(
        muon_groups,
        lr=args.muon_lr,
        weight_decay=args.muon_wd,
        refresh_interval=args.refresh_interval,
        ema_alpha=args.precond_ema,
        damping=args.precond_damping,
        precond_power=args.precond_power,
        left_power=args.left_power,
        right_grad_power=args.right_grad_power,
    )
    if use_precond:
        optimizer2.attach_preconditioner()

    optimizers = [optimizer1, optimizer2]
    assert set(p for opt in optimizers for g in opt.param_groups for p in g["params"]) == set(model.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]

    train_steps = args.train_steps

    def get_eta(step: int) -> float:
        progress = step / train_steps
        if progress < 1 - args.cooldown_frac:
            return 1.0
        return (1 - progress) / args.cooldown_frac

    def set_hparams(step: int) -> float:
        eta = get_eta(step)
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * eta
        return eta

    train_loader = distributed_data_generator(data_dir, "fineweb_train_*.bin", batch_size)

    training_time = 0.0
    last_val_step = 0
    history: List[Dict[str, Any]] = []
    crossed_328: Optional[Dict[str, Any]] = None

    print0(
        f"=== Track 3 [{args.name}] mode={args.mode} steps={train_steps} "
        f"world_size={world_size} seed={args.seed} ==="
    )

    dist.barrier()
    t0 = time.perf_counter()

    for step in range(train_steps + 1):
        val_step_freq = 125 if step / train_steps < 0.9 else 25
        if step == train_steps or step % val_step_freq == 0:
            dist.barrier()
            time_since_last_val = time.perf_counter() - t0
            step_avg = time_since_last_val / (step - last_val_step) if step > 0 else float("nan")
            last_val_step = step
            training_time += time_since_last_val

            model.eval()
            val_loss = torch.zeros((), device=device, dtype=torch.float32)
            with torch.no_grad():
                assert len(val_inputs) % mbs == 0
                for i in range(len(val_inputs) // mbs):
                    val_loss = val_loss + model(val_inputs[i * mbs : (i + 1) * mbs], val_targets[i * mbs : (i + 1) * mbs])
            dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
            val_loss_val = float((val_loss / val_tokens).item())

            rec = {
                "step": step,
                "tokens": step * batch_size,
                "val_loss": round(val_loss_val, 6),
                "train_time_s": round(training_time, 3),
                "step_avg_ms": round(1000.0 * step_avg, 2) if math.isfinite(step_avg) else 0.0,
            }
            wn_a = model.wn_alpha_summary() if use_wn else {}
            if wn_a:
                rec["alpha_attn_mean"] = wn_a["alpha_attn_mean"]
                rec["alpha_mlp_mean"] = wn_a["alpha_mlp_mean"]
            history.append(rec)
            if crossed_328 is None and val_loss_val <= 3.28:
                crossed_328 = {"step": step, "val_loss": round(val_loss_val, 6), "train_time_s": round(training_time, 3)}

            a_msg = f" a_attn={wn_a['alpha_attn_mean']:.3f} a_mlp={wn_a['alpha_mlp_mean']:.3f}" if wn_a else ""
            print0(
                f"[{args.name}] step:{step:4d}/{train_steps} val_loss:{val_loss_val:.5f} "
                f"train_time:{training_time:6.1f}s step_avg:{rec['step_avg_ms']:6.1f}ms{a_msg}"
            )
            model.train()
            dist.barrier()
            t0 = time.perf_counter()

        if step == train_steps:
            break

        inputs, targets = next(train_loader)
        optimizer2.global_step = step
        precond_hooks = (
            enable_precond_hooks(model, center=args.precond_center)
            if (use_precond and optimizer2.precond_flag_for_step(step))
            else []
        )
        wn_freeze_step = int(train_steps * args.wn_freeze_frac)
        do_wn_refresh = use_wn and ((step + 1) <= wn_freeze_step) and ((step + 1) % args.refresh_interval == 0)
        wn_hooks = model.enable_wn_hooks() if do_wn_refresh else []

        # Compute current VN lambda
        eta = get_eta(step)
        if use_vn:
            if args.vn_schedule == "lr_squared":
                cur_lam = args.vn_lambda * (eta ** 2)
            else:
                cur_lam = lambda_schedule(
                    step, train_steps, args.vn_lambda, schedule=args.vn_schedule, decay_frac=args.vn_decay_frac
                )
        else:
            cur_lam = 0.0

        assert len(inputs) % mbs == 0
        n_micro = len(inputs) // mbs
        for i in range(n_micro):
            x_mb = inputs[i * mbs : (i + 1) * mbs]
            y_mb = targets[i * mbs : (i + 1) * mbs]
            if cur_lam > 0.0 and i == n_micro - 1:
                ce_sum, acts = model(x_mb, y_mb, return_acts=True)
                vn_loss, _ = vn_spectral_loss_multi(
                    acts,
                    mode=args.vn_mode,
                    center=args.vn_center,
                    subsample=args.vn_subsample,
                )
                # Scale vn_loss by local_batch_size so all_reduce(SUM) matches reduction="sum" CE over batch_size
                total_loss = ce_sum + (cur_lam * float(local_batch_size)) * vn_loss
                total_loss.backward()
            else:
                model(x_mb, y_mb).backward()

        for h in precond_hooks:
            h.remove()
        for h in wn_hooks:
            h.remove()

        for name, p in model.named_parameters():
            assert p.grad is not None, name
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)

        set_hparams(step)
        for opt in optimizers:
            opt.step()
        model.zero_grad(set_to_none=True)

        if do_wn_refresh:
            model.refresh_whitennorms(compensate=args.wn_compensate, muon_opt=optimizer2)

    if rank == 0:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        final_val = history[-1]["val_loss"]
        best_val = min(r["val_loss"] for r in history)
        result = {
            "name": args.name,
            "config": vars(args),
            "summary": {
                "final_val_loss": final_val,
                "best_val_loss": best_val,
                "total_train_time_s": round(training_time, 3),
                "crossed_328": crossed_328,
            },
            "history": history,
        }
        out_path.write_text(json.dumps(result, indent=2))
        print0(f"=== DONE [{args.name}] final_val={final_val:.5f} best_val={best_val:.5f} time={training_time:.1f}s ===")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
