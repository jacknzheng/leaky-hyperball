"""Modded-nanoGPT 124M architecture with clean activation tap points for VN regularization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 6
    n_embd: int = 768
    block_size: int = 1024
    logit_softcap: float = 30.0
    use_unet_skip: bool = True


def norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))


class Rotary(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.seq_len_cached = 0
        self.cos_cached: Optional[torch.Tensor] = None
        self.sin_cached: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = x.shape[1]
        if seq_len != self.seq_len_cached or self.cos_cached is None or self.cos_cached.device != x.device:
            self.seq_len_cached = seq_len
            t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
            freqs = torch.outer(t, self.inv_freq)
            self.cos_cached = freqs.cos()[None, :, None, :].to(x.dtype)
            self.sin_cached = freqs.sin()[None, :, None, :].to(x.dtype)
        return self.cos_cached, self.sin_cached


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = -x1 * sin + x2 * cos
    return torch.cat((y1, y2), dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.c_qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.rotary = Rotary(self.head_dim, max_seq_len=cfg.block_size)
        # Modded-nanoGPT zero-init on residual projection
        nn.init.zeros_(self.c_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.c_qkv(x).view(B, T, 3, self.n_head, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        cos, sin = self.rotary(q)
        q, k = norm(q), norm(k)  # QK-norm
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
        q = q.transpose(1, 2)  # (B, H, T, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)
        nn.init.zeros_(self.c_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = F.relu(x).square()  # ReLU^2 from modded-nanoGPT
        return self.c_proj(x)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.attn = CausalSelfAttention(cfg)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(norm(x))
        x = x + self.mlp(norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Modded-nanoGPT residual mixing scalars & U-Net skip weights
        self.resid_lambdas = nn.Parameter(torch.ones(cfg.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(cfg.n_layer))
        self.n_encoder = cfg.n_layer // 2
        self.n_decoder = cfg.n_layer - self.n_encoder
        if cfg.use_unet_skip:
            self.skip_weights = nn.Parameter(torch.ones(self.n_decoder))
        else:
            self.skip_weights = None

        # Init matching modded-nanoGPT
        nn.init.normal_(self.wte.weight, mean=0.0, std=0.02)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.c_qkv.weight, mean=0.0, std=0.02)
            nn.init.normal_(blk.mlp.c_fc.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lm_head.weight)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        collect_taps: bool = False,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, torch.Tensor]]:
        taps: Dict[str, torch.Tensor] = {}

        x = norm(self.wte(idx))
        x0 = x
        if collect_taps:
            taps["emb"] = x

        skip_connections = []
        for i, block in enumerate(self.blocks):
            if self.skip_weights is not None and i >= self.n_encoder:
                x = x + self.skip_weights[i - self.n_encoder] * skip_connections.pop()
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            x = block(x)
            if self.skip_weights is not None and i < self.n_encoder:
                skip_connections.append(x)
            if collect_taps:
                taps[f"L{i}"] = x

        x = norm(x)
        if collect_taps:
            taps["final"] = x

        logits = self.lm_head(x)
        if self.cfg.logit_softcap > 0:
            cap = self.cfg.logit_softcap
            logits = cap * torch.tanh(logits / cap)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss, taps

    def param_groups_for_muon_and_adam(self):
        """Split parameters into 2D hidden matrices (Muon) and embed/head/scalars (AdamW)."""
        muon_params = []
        embed_params = [self.wte.weight]
        head_params = [self.lm_head.weight]
        scalar_params = [self.resid_lambdas, self.x0_lambdas]
        if self.skip_weights is not None:
            scalar_params.append(self.skip_weights)

        for blk in self.blocks:
            for p in blk.parameters():
                if p.ndim == 2:
                    muon_params.append(p)
                else:
                    scalar_params.append(p)

        return muon_params, embed_params, head_params, scalar_params
