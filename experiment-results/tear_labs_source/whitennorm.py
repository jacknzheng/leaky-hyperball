"""WhitenNorm: RMSNorm + Learnable-Strength Lagging-EMA Activation Whitening.

Architectural drop-in for pre-branch RMSNorm:
  u = RMSNorm(x; g)
  y = (1 - alpha) * u + alpha * (u @ P_t),   alpha = sigmoid(logit_alpha) in (0, 1)
where P_t = c * (A_t + gamma * (tr(A_t)/d) * I)^(-p) is computed from a strictly lagging
EMA covariance A_t (zero causal leakage, exact inference folding W_merged = W @ M_t).

Optional Zero-Jump Basis Compensation (Natural Neural Networks):
  When P_old -> P_new refreshes every R steps, downstream linear weights update via
  W <- W @ M_old @ M_new^(-1) so forward activations remain continuous to machine precision.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import FineWebDataLoader
from muon import Muon, zeropower_via_newtonschulz5


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.size(-1),), weight=self.gains.type_as(x))


@torch.compiler.disable
@torch.no_grad()
def _wn_collect_hook(module: "WhitenNorm", inputs: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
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
    """RMSNorm + learnable residual whitening M_t = (1 - alpha) * I + alpha * P_t (zero graph breaks)."""

    def __init__(self, dim: int, init_alpha: float = 0.5, power: float = 0.5, damping: float = 0.2, ema_alpha: float = 0.05):
        super().__init__()
        self.dim = dim
        self.power = power
        self.damping = damping
        self.ema_alpha = ema_alpha

        self.gains = nn.Parameter(torch.ones(dim))
        init_a = min(max(init_alpha, 1e-3), 1.0 - 1e-3)
        self.logit_alpha = nn.Parameter(torch.tensor(math.log(init_a / (1.0 - init_a)), dtype=torch.float32))

        self.register_buffer("P", torch.eye(dim, dtype=torch.float32))
        self.register_buffer("P_bf16", torch.eye(dim, dtype=torch.bfloat16))
        self.register_buffer("cov_ema", torch.eye(dim, dtype=torch.float32))
        self.register_buffer("cov_accum", torch.zeros(dim, dim, dtype=torch.float32), persistent=False)
        self.register_buffer("cov_count", torch.zeros((), dtype=torch.float32), persistent=False)
        self._has_ema = False

    def alpha_val(self) -> float:
        return float(torch.sigmoid(self.logit_alpha.detach()).item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = F.rms_norm(x, (x.size(-1),), weight=self.gains.type_as(x))
        a = torch.sigmoid(self.logit_alpha).to(u.dtype)
        w_u = F.linear(u, self.P_bf16 if u.dtype == torch.bfloat16 else self.P.to(u.dtype))
        return (1.0 - a) * u + a * w_u

    @torch.no_grad()
    def refresh_and_compensate(
        self,
        downstream_linears: List[nn.Linear],
        compensate: bool = True,
        muon_opt: Optional[torch.optim.Optimizer] = None,
    ) -> float:
        """Update lagging-EMA whitener P and optionally compensate downstream W for zero jump."""
        cnt = float(self.cov_count.item())
        if cnt <= 0.0:
            return 0.0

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

        # RMS-preserving scale: E[||u P_new||^2] == E[||u||^2] so alpha controls pure whitening, not scale
        tr_out = float((P_raw * (self.cov_ema @ P_raw)).sum().item())
        scale = math.sqrt(max(tr_in, 1e-8) / max(tr_out, 1e-8))
        P_new = P_raw * scale

        a = float(torch.sigmoid(self.logit_alpha.detach()).item())
        eye = torch.eye(d, device=self.P.device, dtype=torch.float32)
        M_old = (1.0 - a) * eye + a * self.P
        M_new = (1.0 - a) * eye + a * P_new

        delta_norm = float((P_new - self.P).norm().item() / max(self.P.norm().item(), 1e-8))
        self.P.copy_(P_new)
        self.P_bf16.copy_(P_new.to(torch.bfloat16))

        if compensate and downstream_linears:
            # W_new = W_old @ M_old @ M_new^(-1)  =>  (u @ M_new) @ W_new.T == (u @ M_old) @ W_old.T
            T_w = torch.linalg.solve(M_new, M_old).T  # M_old @ M_new^(-1) (symmetric)
            T_g = torch.linalg.solve(M_old, M_new).T  # covariant transform for momentum: M_old^(-1) @ M_new
            for lin in downstream_linears:
                w = lin.weight.data
                w.copy_((w.float() @ T_w).to(w.dtype))
                if muon_opt is not None and lin.weight in muon_opt.state:
                    st = muon_opt.state[lin.weight]
                    if "momentum_buffer" in st:
                        mb = st["momentum_buffer"]
                        mb.copy_((mb.float() @ T_g).to(mb.dtype))

        return delta_norm


# ============================================================
# Clean train_gpt_simple-faithful GPT with optional WhitenNorm
# ============================================================

class Linear(nn.Linear):
    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))


class Rotary(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim // 4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim // 4)]))

    def forward(self, x_BTHD: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(x_BTHD.size(1), dtype=torch.float32, device=x_BTHD.device)
        theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
        cos, sin = theta.cos(), theta.sin()
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim: int = 128):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, hdim)
        self.v = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)
        self.rotary = Rotary(head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc = Linear(dim, 4 * dim)
        self.proj = Linear(4 * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.fc(x).relu().square())


class Block(nn.Module):
    def __init__(self, dim: int, wn_where: str, wn_kwargs: Dict[str, Any]):
        super().__init__()
        self.attn = CausalSelfAttention(dim)
        self.mlp = MLP(dim)
        self.norm1: nn.Module = WhitenNorm(dim, **wn_kwargs) if wn_where in ("both", "attn") else RMSNorm(dim)
        self.norm2: nn.Module = WhitenNorm(dim, **wn_kwargs) if wn_where in ("both", "mlp") else RMSNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class SimpleGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int = 50304,
        num_layers: int = 12,
        model_dim: int = 768,
        wn_where: str = "none",  # "none" | "both" | "attn" | "mlp"
        wn_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        wn_kwargs = wn_kwargs or {}
        self.wn_where = wn_where
        self.use_whitennorm = wn_where != "none"
        self.embed = nn.Embedding(vocab_size, model_dim)
        self.blocks = nn.ModuleList([Block(model_dim, wn_where, wn_kwargs) for _ in range(num_layers)])
        self.proj = Linear(model_dim, vocab_size)
        self.norm1 = RMSNorm(model_dim)
        self.norm2 = RMSNorm(model_dim)

        # Exact train_gpt_simple parameter initialization
        for name, p in self.named_parameters():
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
                w.fill_(1.0)
            elif name.endswith("logit_alpha"):
                pass
            else:
                raise RuntimeError(f"Unexpected param: {name}")

    def enable_wn_hooks(self) -> List[Any]:
        hooks = []
        for blk in self.blocks:
            if isinstance(blk.norm1, WhitenNorm):
                hooks.append(blk.norm1.register_forward_hook(_wn_collect_hook))
            if isinstance(blk.norm2, WhitenNorm):
                hooks.append(blk.norm2.register_forward_hook(_wn_collect_hook))
        return hooks

    def refresh_whitennorms(self, compensate: bool = True, muon_opt: Optional[torch.optim.Optimizer] = None) -> Dict[str, float]:
        if not self.use_whitennorm:
            return {}
        deltas = []
        for blk in self.blocks:
            if isinstance(blk.norm1, WhitenNorm):
                deltas.append(blk.norm1.refresh_and_compensate([blk.attn.q, blk.attn.k, blk.attn.v], compensate=compensate, muon_opt=muon_opt))
            if isinstance(blk.norm2, WhitenNorm):
                deltas.append(blk.norm2.refresh_and_compensate([blk.mlp.fc], compensate=compensate, muon_opt=muon_opt))
        return {"wn_delta_mean": sum(deltas) / max(len(deltas), 1)}

    def alpha_snapshot(self) -> Dict[str, Any]:
        if not self.use_whitennorm:
            return {}
        a_attn = [blk.norm1.alpha_val() for blk in self.blocks if isinstance(blk.norm1, WhitenNorm)]
        a_mlp = [blk.norm2.alpha_val() for blk in self.blocks if isinstance(blk.norm2, WhitenNorm)]
        out: Dict[str, Any] = {}
        if a_attn:
            out["alpha_attn_mean"] = round(sum(a_attn) / len(a_attn), 4)
            out["alpha_attn_layers"] = [round(v, 4) for v in a_attn]
        if a_mlp:
            out["alpha_mlp_mean"] = round(sum(a_mlp) / len(a_mlp), 4)
            out["alpha_mlp_layers"] = [round(v, 4) for v in a_mlp]
        return out

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        x = self.norm1(self.embed(inputs))
        for block in self.blocks:
            x = block(x)
        logits = self.proj(self.norm2(x)).float()
        logits = 15.0 * logits * (logits.square() + 15.0**2).rsqrt()
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))


@torch.no_grad()
def evaluate_val(model: nn.Module, val_loader: FineWebDataLoader, val_batches: int, device: torch.device) -> float:
    model.eval()
    val_loader.reset()
    total = 0.0
    for _ in range(val_batches):
        x, y = val_loader.next_batch(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = model(x, y)
        total += float(loss.item())
    model.train()
    return total / float(val_batches)


def run_whitennorm_experiment(cfg: Dict[str, Any]) -> Dict[str, Any]:
    seed = int(cfg.get("seed", 1337))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    data_dir = Path(cfg["data_dir"])
    train_shards = sorted(data_dir.glob("fineweb_train_*.bin"))
    val_shards = sorted(data_dir.glob("fineweb_val_*.bin"))

    batch_size = int(cfg.get("batch_size", 32))
    seq_len = int(cfg.get("seq_len", 1024))
    grad_accum = int(cfg.get("grad_accum", 8))  # 262,144 tokens/step
    total_steps = int(cfg.get("total_steps", 1000))
    eval_every = int(cfg.get("eval_every", 50))
    val_batches = int(cfg.get("val_batches", 64))
    cooldown_frac = float(cfg.get("cooldown_frac", 0.5))

    wn_where = str(cfg.get("wn_where", "both" if cfg.get("use_whitennorm", False) else "none"))
    use_wn = wn_where != "none"
    wn_refresh = int(cfg.get("wn_refresh", 32))
    wn_compensate = bool(cfg.get("wn_compensate", True))
    wn_freeze_frac = float(cfg.get("wn_freeze_frac", 0.85))  # freeze P_t during final 15% of cooldown
    wn_kwargs = dict(
        init_alpha=float(cfg.get("wn_init_alpha", 0.5)),
        power=float(cfg.get("wn_power", 0.5)),
        damping=float(cfg.get("wn_damping", 0.2)),
        ema_alpha=float(cfg.get("wn_ema_alpha", 0.05)),
    )

    raw_model = SimpleGPT(wn_where=wn_where, wn_kwargs=wn_kwargs).to(device)
    opt_kind = str(cfg.get("optimizer", "muon"))

    muon_opt = None
    if opt_kind == "muon":
        embed_p = [raw_model.embed.weight]
        proj_p = [raw_model.proj.weight]
        block_2d = [p for p in raw_model.blocks.parameters() if p.ndim >= 2]
        wn_alpha_p = [p for n, p in raw_model.named_parameters() if n.endswith("logit_alpha")]
        other_1d = [p for n, p in raw_model.named_parameters() if p.ndim < 2 and not n.endswith("logit_alpha")]
        adam_groups = [
            dict(params=embed_p, lr=float(cfg.get("embed_lr", 0.7)), weight_decay=0.001),
            dict(params=proj_p, lr=float(cfg.get("proj_lr", 0.004)), weight_decay=0.001),
            dict(params=other_1d, lr=float(cfg.get("scalar_lr", 0.015)), weight_decay=0.001),
        ]
        if wn_alpha_p:
            adam_groups.append(dict(params=wn_alpha_p, lr=float(cfg.get("alpha_lr", 0.05)), weight_decay=0.0))
        opt1 = torch.optim.AdamW(adam_groups, betas=(0.8, 0.95), eps=1e-10, fused=True)
        muon_opt = Muon(block_2d, lr=float(cfg.get("muon_lr", 0.025)), weight_decay=float(cfg.get("muon_wd", 0.05)))
        optimizers = [opt1, muon_opt]
    elif opt_kind == "adamw":
        decay_p = [p for n, p in raw_model.named_parameters() if p.ndim >= 2 and "embed" not in n]
        wn_alpha_p = [p for n, p in raw_model.named_parameters() if n.endswith("logit_alpha")]
        nodecay_p = [p for n, p in raw_model.named_parameters() if (p.ndim < 2 or "embed" in n) and not n.endswith("logit_alpha")]
        groups = [
            dict(params=decay_p, lr=float(cfg.get("adam_lr", 1.5e-3)), weight_decay=0.1),
            dict(params=nodecay_p, lr=float(cfg.get("adam_lr", 1.5e-3)), weight_decay=0.0),
        ]
        if wn_alpha_p:
            groups.append(dict(params=wn_alpha_p, lr=float(cfg.get("alpha_lr", 0.05)), weight_decay=0.0))
        optimizers = [torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, fused=True)]
    else:
        raise ValueError(opt_kind)

    for opt in optimizers:
        for g in opt.param_groups:
            g["initial_lr"] = g["lr"]

    model = torch.compile(raw_model, dynamic=False)

    train_loader = FineWebDataLoader(train_shards, batch_size=batch_size, seq_len=seq_len)
    val_loader = FineWebDataLoader(val_shards, batch_size=batch_size, seq_len=seq_len)

    # Warmup compile outside timer (zero-graph-break compiled forward)
    xw, yw = train_loader.next_batch(device)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        lw = model(xw, yw)
    lw.backward()
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    if muon_opt is not None:
        for shape in {(p.shape[0], p.shape[1]) for p in muon_opt.param_groups[0]["params"]}:
            _ = zeropower_via_newtonschulz5(torch.randn(shape, device=device, dtype=torch.float32))
    train_loader.reset()
    torch.cuda.synchronize()

    val0 = evaluate_val(raw_model, val_loader, val_batches, device)
    history: List[Dict[str, Any]] = [{"step": 0, "train_time_s": 0.0, "val_loss": round(val0, 5), **raw_model.alpha_snapshot()}]
    train_time_s = 0.0
    best_val = val0
    freeze_step = int(total_steps * wn_freeze_frac)

    model.train()
    for step in range(1, total_steps + 1):
        # Warmup (20 steps for adamw, 0 for muon like PR #323) + flat + linear cooldown
        progress = (step - 1) / float(total_steps)
        if opt_kind == "adamw" and step <= 20:
            eta = step / 20.0
        elif progress < 1.0 - cooldown_frac:
            eta = 1.0
        else:
            eta = max(0.02, (1.0 - progress) / cooldown_frac)
        for opt in optimizers:
            for g in opt.param_groups:
                g["lr"] = g["initial_lr"] * eta

        do_refresh = use_wn and (step <= freeze_step) and (step % wn_refresh == 0)
        hooks = raw_model.enable_wn_hooks() if do_refresh else []

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        ce_accum = 0.0
        for _ in range(grad_accum):
            x, y = train_loader.next_batch(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(x, y)
            ce_accum += float(loss.detach().item()) / grad_accum
            (loss / grad_accum).backward()

        for h in hooks:
            h.remove()
        for opt in optimizers:
            opt.step()
            opt.zero_grad(set_to_none=True)

        if do_refresh:
            raw_model.refresh_whitennorms(compensate=wn_compensate, muon_opt=muon_opt)

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        train_time_s += dt

        if not math.isfinite(ce_accum):
            raise RuntimeError(f"Non-finite loss at step {step}: {ce_accum}")

        if step % eval_every == 0 or step == total_steps:
            val_loss = evaluate_val(raw_model, val_loader, val_batches, device)
            best_val = min(best_val, val_loss)
            snap = raw_model.alpha_snapshot()
            rec: Dict[str, Any] = {
                "step": step,
                "train_time_s": round(train_time_s, 3),
                "step_ms": round(dt * 1000.0, 2),
                "train_ce": round(ce_accum, 5),
                "val_loss": round(val_loss, 5),
            }
            if snap:
                for k in ("alpha_attn_mean", "alpha_mlp_mean", "alpha_attn_layers", "alpha_mlp_layers"):
                    if k in snap:
                        rec[k] = snap[k]
            history.append(rec)
            parts = []
            if "alpha_attn_mean" in snap:
                parts.append(f"a_attn={snap['alpha_attn_mean']:.3f}")
            if "alpha_mlp_mean" in snap:
                parts.append(f"a_mlp={snap['alpha_mlp_mean']:.3f}")
            a_str = (" " + " ".join(parts)) if parts else ""
            print(
                f"[{cfg['name']}] step {step:4d}/{total_steps} time={train_time_s:5.1f}s "
                f"({dt*1000:5.1f}ms) ce={ce_accum:.4f} val={val_loss:.4f}{a_str}",
                flush=True,
            )

    res = {
        "name": cfg["name"],
        "config": cfg,
        "summary": {
            "final_val_loss": history[-1]["val_loss"],
            "best_val_loss": round(best_val, 5),
            "total_train_time_s": round(train_time_s, 3),
            "final_alphas": raw_model.alpha_snapshot(),
        },
        "history": history,
    }
    if cfg.get("out_path"):
        p = Path(cfg["out_path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2))
    return res
