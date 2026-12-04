"""Von Neumann entropy activation regularizer and per-layer spectral telemetry.

Dual covariance trick:
  For row-normalized activations Z_hat in R^{M x D},
  G = (1/M) Z_hat Z_hat^T in R^{M x M} and rho = (1/M) Z_hat^T Z_hat in R^{D x D}
  share identical nonzero eigenvalues and tr(rho) = 1.
  In LM pretraining M = B*T >> D (e.g. 32768 >> 768), so we always work in D x D.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _subsample_tokens(x: torch.Tensor, max_tokens: int, deterministic: bool = False) -> torch.Tensor:
    """Flatten (B, T, D) -> (M, D) with at most max_tokens uniformly spaced/sampled tokens."""
    flat = x.reshape(-1, x.shape[-1])
    n = flat.shape[0]
    if max_tokens <= 0 or n <= max_tokens:
        return flat
    if deterministic:
        idx = torch.linspace(0, n - 1, steps=max_tokens, device=flat.device, dtype=torch.long)
    else:
        # Random offset + uniform stride: covers full batch & all positions, zero alloc overhead vs randperm
        stride = n // max_tokens
        offset = int(torch.randint(0, max(stride, 1), (1,), device=flat.device).item())
        idx = (torch.arange(max_tokens, device=flat.device) * stride + offset) % n
    return flat.index_select(0, idx)


def _density_matrix(
    x: torch.Tensor,
    center: bool = False,
    l2_norm: bool = True,
    max_tokens: int = 4096,
    deterministic: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build trace-1 PSD density matrix rho in R^{D x D} in float32, returning (rho, z_hat)."""
    z = _subsample_tokens(x, max_tokens=max_tokens, deterministic=deterministic).float()
    if center:
        z = z - z.mean(dim=0, keepdim=True)
    if l2_norm:
        z = F.normalize(z, p=2, dim=-1, eps=1e-6)
        rho = (z.T @ z) / float(z.shape[0])
    else:
        cov = (z.T @ z) / float(z.shape[0])
        tr = cov.diagonal().sum().clamp_min(1e-8)
        rho = cov / tr
    rho = 0.5 * (rho + rho.T)
    return rho, z


@torch.compiler.disable
def _vn_from_rho(rho: torch.Tensor, eps: float = 1e-7) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Von Neumann entropy S(rho) = -sum lambda_i log(lambda_i) via eigvalsh."""
    eigvals = torch.linalg.eigvalsh(rho).clamp_min(eps)
    entropy = -(eigvals * eigvals.log()).sum()
    top1 = eigvals[-1]
    return entropy, eigvals, top1


@torch.compiler.disable
def _vn_from_rho_batch(rhos: torch.Tensor, eps: float = 1e-7) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched Von Neumann entropy over (L, D, D) density matrices in one cuSOLVER call."""
    eigvals = torch.linalg.eigvalsh(rhos).clamp_min(eps)
    entropies = -(eigvals * eigvals.log()).sum(dim=-1)  # (L,)
    top1s = eigvals[..., -1]
    return entropies, eigvals, top1s


def vn_spectral_loss_multi(
    xs: list[torch.Tensor],
    mode: str = "vn",
    center: bool = False,
    subsample: int = 4096,
    eps: float = 1e-7,
    deterministic: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Batched multi-layer spectral loss (mathematically identical to mean over layers, single GPU eigvalsh)."""
    if mode == "none" or not xs:
        zero = xs[0].new_zeros((), dtype=torch.float32) if xs else torch.zeros(())
        return zero, {}

    rhos = []
    anisos = []
    for x in xs:
        rho, z_hat = _density_matrix(
            x,
            center=center,
            l2_norm=True,
            max_tokens=subsample,
            deterministic=deterministic,
        )
        rhos.append(rho)
        anisos.append(float((z_hat.mean(dim=0).pow(2).sum()).detach().item()))

    rho_stack = torch.stack(rhos, dim=0)  # (L, D, D)
    d = rho_stack.shape[-1]
    aniso = sum(anisos) / len(anisos)

    if mode == "vn":
        entropies, _, top1s = _vn_from_rho_batch(rho_stack, eps=eps)
        loss = -entropies.mean()
        return loss, {
            "entropy": float(entropies.mean().detach().item()),
            "erank": float(torch.exp(entropies.detach()).mean().item()),
            "top1": float(top1s.mean().detach().item()),
            "aniso": aniso,
        }

    if mode == "renyi2":
        tr2 = (rho_stack * rho_stack).sum(dim=(-2, -1)).clamp_min(eps)
        h2 = -tr2.log()
        loss = -h2.mean()
        return loss, {
            "entropy": float(h2.mean().detach().item()),
            "erank": float((1.0 / tr2.detach()).mean().item()),
            "aniso": aniso,
        }

    if mode == "renyi2_tr":
        tr2 = (rho_stack * rho_stack).sum(dim=(-2, -1))
        loss = float(d) * tr2.mean()
        return loss, {
            "entropy": float((-tr2.detach().clamp_min(eps).log()).mean().item()),
            "erank": float((1.0 / tr2.detach().clamp_min(eps)).mean().item()),
            "aniso": aniso,
        }

    raise ValueError(f"Unknown vn mode: {mode!r}")


def vn_spectral_loss(
    x: torch.Tensor,
    mode: str = "vn",
    center: bool = False,
    subsample: int = 4096,
    eps: float = 1e-7,
    deterministic: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Return (aux_loss_to_minimize, scalar_stats).

    Minimizing aux_loss maximizes spectral entropy (flattens activation eigenvalues):
      - mode="vn":          loss = -S(rho) = +sum lambda_i log(lambda_i)  (max entropy = log D)
      - mode="renyi2":      loss = -H_2(rho) = +log(tr(rho^2))            (same flat optimum, pure matmul)
      - mode="renyi2_tr":   loss = D * tr(rho^2)                          (polynomial / Frobenius whitening)
    """
    if mode == "none":
        zero = x.new_zeros((), dtype=torch.float32)
        return zero, {}

    rho, z_hat = _density_matrix(
        x,
        center=center,
        l2_norm=True,
        max_tokens=subsample,
        deterministic=deterministic,
    )
    d = rho.shape[0]
    aniso = float((z_hat.mean(dim=0).pow(2).sum()).detach().item())

    if mode == "vn":
        entropy, _, top1 = _vn_from_rho(rho, eps=eps)
        loss = -entropy
        stats = {
            "entropy": float(entropy.detach().item()),
            "erank": float(torch.exp(entropy.detach()).item()),
            "top1": float(top1.detach().item()),
            "aniso": aniso,
        }
        return loss, stats

    if mode == "renyi2":
        tr2 = (rho * rho).sum().clamp_min(eps)
        h2 = -tr2.log()
        loss = -h2
        stats = {
            "entropy": float(h2.detach().item()),
            "erank": float((1.0 / tr2.detach()).item()),
            "aniso": aniso,
        }
        return loss, stats

    if mode == "renyi2_tr":
        tr2 = (rho * rho).sum()
        loss = float(d) * tr2
        stats = {
            "entropy": float((-tr2.detach().clamp_min(eps).log()).item()),
            "erank": float((1.0 / tr2.detach().clamp_min(eps)).item()),
            "aniso": aniso,
        }
        return loss, stats

    raise ValueError(f"Unknown vn mode: {mode!r}")


def lambda_schedule(
    step: int,
    total_steps: int,
    lam: float,
    schedule: str = "constant",
    decay_frac: float = 0.5,
) -> float:
    """Compute auxiliary loss weight lambda(step)."""
    if lam <= 0.0:
        return 0.0
    if schedule == "constant":
        return float(lam)
    cutoff = max(1, int(round(total_steps * decay_frac)))
    if step >= cutoff:
        return 0.0
    progress = step / float(cutoff)
    if schedule == "linear_decay":
        return float(lam * (1.0 - progress))
    if schedule == "cosine_decay":
        return float(lam * 0.5 * (1.0 + math.cos(math.pi * progress)))
    raise ValueError(f"Unknown schedule: {schedule!r}")


class DiscardedProjector(nn.Module):
    """Optional training-only 2-layer MLP projector (Naked VN ablation)."""

    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            nn.GELU(),
            nn.Linear(dim, dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def measure_layer_ranks(
    layer_acts: Dict[str, torch.Tensor],
    max_tokens: int = 4096,
    eps: float = 1e-7,
) -> Dict[str, Dict[str, float]]:
    """Measure raw, l2-normalized, and centered effective rank + anisotropy per layer."""
    out: Dict[str, Dict[str, float]] = {}
    for name, act in layer_acts.items():
        rho_raw, _ = _density_matrix(act, center=False, l2_norm=False, max_tokens=max_tokens, deterministic=True)
        s_raw, _, top1_raw = _vn_from_rho(rho_raw, eps=eps)

        rho_l2, z_l2 = _density_matrix(act, center=False, l2_norm=True, max_tokens=max_tokens, deterministic=True)
        s_l2, _, top1_l2 = _vn_from_rho(rho_l2, eps=eps)

        rho_ctr, _ = _density_matrix(act, center=True, l2_norm=True, max_tokens=max_tokens, deterministic=True)
        s_ctr, _, top1_ctr = _vn_from_rho(rho_ctr, eps=eps)

        # Effective rank via Renyi-2 on l2-normalized activations for comparison
        tr2_l2 = float((rho_l2 * rho_l2).sum().clamp_min(eps).item())
        aniso = float(z_l2.mean(dim=0).pow(2).sum().item())

        out[name] = {
            "erank_raw": float(torch.exp(s_raw).item()),
            "erank_l2": float(torch.exp(s_l2).item()),
            "erank_centered": float(torch.exp(s_ctr).item()),
            "erank_renyi2": 1.0 / tr2_l2,
            "top1_raw": float(top1_raw.item()),
            "top1_l2": float(top1_l2.item()),
            "top1_centered": float(top1_ctr.item()),
            "aniso": aniso,
        }
    return out


def parse_tap_layers(spec: str | Iterable[int], n_layer: int) -> Tuple[str, ...]:
    """Normalize layer tap specification like '5,9' or 'final' or 'all'."""
    if not spec:
        return ()
    if isinstance(spec, str):
        s = spec.strip().lower()
        if s in ("none", ""):
            return ()
        if s == "all":
            return tuple(f"L{i}" for i in range(n_layer))
        if s == "rotate":
            return ("rotate",)
        parts = [p.strip() for p in s.split(",") if p.strip()]
        keys = []
        for p in parts:
            if p == "final":
                keys.append("final")
            elif p.startswith("l") and p[1:].isdigit():
                keys.append(f"L{int(p[1:])}")
            elif p.isdigit():
                keys.append(f"L{int(p)}")
            else:
                raise ValueError(f"Invalid tap layer spec item: {p!r}")
        return tuple(keys)
    return tuple(f"L{int(i)}" for i in spec)
