"""Training + rank telemetry loop for VN-regularized modded-nanoGPT speedrun."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from data import FineWebDataLoader
from model import GPT, GPTConfig
from muon import Muon
from vn_reg import (
    DiscardedProjector,
    lambda_schedule,
    measure_layer_ranks,
    parse_tap_layers,
    vn_spectral_loss,
    vn_spectral_loss_multi,
)


def trapezoidal_lr_mult(step: int, total_steps: int, warmup_steps: int = 20, cooldown_frac: float = 0.4) -> float:
    """Modded-nanoGPT trapezoidal LR schedule: short warmup -> flat -> linear cooldown."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / float(warmup_steps)
    cooldown_steps = max(1, int(round(total_steps * cooldown_frac)))
    cooldown_start = total_steps - cooldown_steps
    if step < cooldown_start:
        return 1.0
    rem = max(0, total_steps - step)
    return max(0.05, rem / float(cooldown_steps))


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    val_loader: FineWebDataLoader,
    val_batches: int,
    device: torch.device,
    use_amp: bool,
    measure_ranks: bool = False,
) -> Tuple[float, Optional[Dict[str, Dict[str, float]]]]:
    model.eval()
    val_loader.reset()
    total_loss = 0.0
    ranks = None
    all_keys = tuple(f"L{i}" for i in range(model.cfg.n_layer)) + ("final",)

    for bi in range(val_batches):
        x, y = val_loader.next_batch(device)
        need_taps = measure_ranks and bi == 0
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            _, loss, taps = model(x, targets=y, collect_taps=need_taps)
        total_loss += float(loss.item())
        if need_taps:
            ranks = measure_layer_ranks({k: taps[k] for k in all_keys}, max_tokens=4096)

    model.train()
    return total_loss / float(val_batches), ranks


def run_experiment(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run one controlled training arm and return full structured telemetry."""
    seed = int(cfg.get("seed", 1337))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    data_dir = Path(cfg["data_dir"])
    train_shards = sorted(data_dir.glob("fineweb_train_*.bin"))
    val_shards = sorted(data_dir.glob("fineweb_val_*.bin"))
    if not train_shards or not val_shards:
        raise FileNotFoundError(f"Missing FineWeb shards in {data_dir}")

    batch_size = int(cfg.get("batch_size", 32))
    seq_len = int(cfg.get("seq_len", 1024))
    grad_accum = int(cfg.get("grad_accum", 8))  # 32 * 1024 * 8 = 262,144 tokens/step
    total_steps = int(cfg.get("total_steps", 1000))
    eval_every = int(cfg.get("eval_every", 50))
    rank_eval_every = int(cfg.get("rank_eval_every", 100))
    val_batches = int(cfg.get("val_batches", 64))  # 64 * 32 * 1024 = 2,097,152 tokens
    compile_model = bool(cfg.get("compile", True)) and device.type == "cuda"

    opt_kind = str(cfg.get("optimizer", "muon"))  # "muon" | "adamw"
    warmup_steps = int(cfg.get("warmup_steps", 20))
    cooldown_frac = float(cfg.get("cooldown_frac", 0.4))

    vn_mode = str(cfg.get("vn_mode", "none"))  # "none" | "vn" | "renyi2" | "renyi2_tr"
    vn_lambda = float(cfg.get("vn_lambda", 0.0))
    vn_layers_raw = cfg.get("vn_layers", "none")
    vn_every_k = int(cfg.get("vn_every_k", 1))
    vn_subsample = int(cfg.get("vn_subsample", 4096))
    vn_center = bool(cfg.get("vn_center", False))
    vn_schedule = str(cfg.get("vn_schedule", "constant"))
    vn_decay_frac = float(cfg.get("vn_decay_frac", 0.5))
    vn_use_projector = bool(cfg.get("vn_use_projector", False))
    vn_scale_every_k = bool(cfg.get("vn_scale_every_k", False))

    model_cfg = GPTConfig(
        vocab_size=50304,
        n_layer=int(cfg.get("n_layer", 12)),
        n_head=int(cfg.get("n_head", 6)),
        n_embd=int(cfg.get("n_embd", 768)),
        block_size=seq_len,
        logit_softcap=float(cfg.get("logit_softcap", 30.0)),
        use_unet_skip=bool(cfg.get("use_unet_skip", True)),
    )

    raw_model = GPT(model_cfg).to(device)
    tap_layers = parse_tap_layers(vn_layers_raw, model_cfg.n_layer)
    rotate_layers = tap_layers == ("rotate",)

    projectors = nn.ModuleDict()
    if vn_use_projector and vn_mode != "none" and vn_lambda > 0:
        proj_keys = [f"L{i}" for i in range(model_cfg.n_layer)] if rotate_layers else list(tap_layers)
        for k in proj_keys:
            projectors[k] = DiscardedProjector(model_cfg.n_embd).to(device)

    # Optimizers
    optimizers: List[torch.optim.Optimizer] = []
    base_lrs: List[List[float]] = []

    if opt_kind == "muon":
        muon_params, embed_params, head_params, scalar_params = raw_model.param_groups_for_muon_and_adam()
        adam_groups = [
            {"params": embed_params, "lr": float(cfg.get("embed_lr", 0.3)), "weight_decay": 0.0},
            {"params": head_params, "lr": float(cfg.get("head_lr", 0.004)), "weight_decay": 0.0},
            {"params": scalar_params, "lr": float(cfg.get("scalar_lr", 0.04)), "weight_decay": 0.0},
        ]
        if len(projectors) > 0:
            adam_groups.append({"params": list(projectors.parameters()), "lr": 1e-3, "weight_decay": 0.0})
        opt_adam = torch.optim.AdamW(adam_groups, betas=(0.8, 0.95), eps=1e-10, fused=(device.type == "cuda"))
        opt_muon = Muon(
            muon_params,
            lr=float(cfg.get("muon_lr", 0.05)),
            momentum=float(cfg.get("muon_momentum", 0.95)),
            weight_decay=float(cfg.get("muon_wd", 0.0)),
        )
        optimizers = [opt_adam, opt_muon]
    elif opt_kind == "adamw":
        decay_params = [p for n, p in raw_model.named_parameters() if p.ndim >= 2 and "wte" not in n]
        nodecay_params = [p for n, p in raw_model.named_parameters() if p.ndim < 2 or "wte" in n]
        if len(projectors) > 0:
            decay_params.extend(list(projectors.parameters()))
        adam_lr = float(cfg.get("adam_lr", 1.5e-3))
        opt_adam = torch.optim.AdamW(
            [
                {"params": decay_params, "lr": adam_lr, "weight_decay": float(cfg.get("adam_wd", 0.1))},
                {"params": nodecay_params, "lr": adam_lr, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=(device.type == "cuda"),
        )
        optimizers = [opt_adam]
    else:
        raise ValueError(f"Unknown optimizer: {opt_kind!r}")

    for opt in optimizers:
        base_lrs.append([g["lr"] for g in opt.param_groups])

    model = torch.compile(raw_model) if compile_model else raw_model

    train_loader = FineWebDataLoader(train_shards, batch_size=batch_size, seq_len=seq_len)
    val_loader = FineWebDataLoader(val_shards, batch_size=batch_size, seq_len=seq_len)

    history: List[Dict[str, Any]] = []
    rank_history: List[Dict[str, Any]] = []
    tokens_per_step = batch_size * seq_len * grad_accum

    # Step 0 eval + rank snapshot (excluded from train_time_s)
    val0, ranks0 = evaluate_val(raw_model, val_loader, val_batches, device, use_amp, measure_ranks=True)
    history.append({
        "step": 0,
        "tokens": 0,
        "train_time_s": 0.0,
        "val_loss": val0,
    })
    if ranks0 is not None:
        rank_history.append({"step": 0, "train_time_s": 0.0, "val_loss": val0, "layers": ranks0})

    # Warmup compile on dummy forward+backward + Muon Newton-Schulz outside train timer
    if compile_model:
        x_w, y_w = train_loader.next_batch(device)
        for ct in (False, True) if (vn_mode != "none" and vn_lambda > 0) else (False,):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, loss_w, taps_w = model(x_w, targets=y_w, collect_taps=ct)
            if ct and "L5" in taps_w:
                v_w, _ = vn_spectral_loss(taps_w["L5"], mode=vn_mode, center=vn_center, subsample=vn_subsample)
                loss_w = loss_w + 0.0 * v_w
            loss_w.backward()
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
        if opt_kind == "muon":
            from muon import zeropower_via_newtonschulz5

            for shape in {(p.shape[0], p.shape[1]) for p in optimizers[1].param_groups[0]["params"]}:
                _ = zeropower_via_newtonschulz5(torch.randn(shape, device=device, dtype=torch.float32))
        train_loader.reset()
        torch.cuda.synchronize()

    train_time_s = 0.0
    best_val = val0
    thresholds = [4.0, 3.8, 3.6, 3.5, 3.45, 3.4, 3.35, 3.3]
    crossed: Dict[str, Dict[str, float]] = {}

    model.train()
    for step in range(1, total_steps + 1):
        lr_mult = trapezoidal_lr_mult(step - 1, total_steps, warmup_steps=warmup_steps, cooldown_frac=cooldown_frac)
        for opt, lrs in zip(optimizers, base_lrs):
            for g, blr in zip(opt.param_groups, lrs):
                g["lr"] = blr * lr_mult

        # Modded-nanoGPT Muon momentum warmup (0.85 -> 0.95 over first 100 steps)
        if opt_kind == "muon":
            frac = min(step / 100.0, 1.0)
            target_mom = float(cfg.get("muon_momentum", 0.95))
            optimizers[1].param_groups[0]["momentum"] = (1.0 - frac) * 0.85 + frac * target_mom

        cur_lam = lambda_schedule(step - 1, total_steps, vn_lambda, schedule=vn_schedule, decay_frac=vn_decay_frac)
        do_vn = (
            vn_mode != "none"
            and cur_lam > 0.0
            and len(tap_layers) > 0
            and ((step - 1) % vn_every_k == 0)
        )
        if do_vn:
            if rotate_layers:
                active_taps = (f"L{(step - 1) % model_cfg.n_layer}",)
            else:
                active_taps = tap_layers
        else:
            active_taps = None

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        ce_accum = 0.0
        vn_accum = 0.0
        vn_erank_last = 0.0
        vn_micro_only_last = bool(cfg.get("vn_last_micro_only", True))

        for micro in range(grad_accum):
            x, y = train_loader.next_batch(device)
            micro_taps = active_taps if (do_vn and (not vn_micro_only_last or micro == grad_accum - 1)) else None
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, ce_loss, taps = model(x, targets=y, collect_taps=(micro_taps is not None))

            ce_accum += float(ce_loss.detach().item()) / grad_accum
            total_loss = ce_loss / grad_accum

            if micro_taps is not None and len(taps) > 0:
                hs = []
                for k in micro_taps:
                    h = taps[k]
                    if vn_use_projector and k in projectors:
                        h = projectors[k](h)
                    hs.append(h)
                if len(hs) == 1:
                    vn_mean, v_stats = vn_spectral_loss(
                        hs[0],
                        mode=vn_mode,
                        center=vn_center,
                        subsample=vn_subsample,
                    )
                else:
                    vn_mean, v_stats = vn_spectral_loss_multi(
                        hs,
                        mode=vn_mode,
                        center=vn_center,
                        subsample=vn_subsample,
                    )
                scale_k = float(vn_every_k) if vn_scale_every_k else 1.0
                micro_div = 1.0 if vn_micro_only_last else float(grad_accum)
                total_loss = total_loss + (cur_lam * scale_k / micro_div) * vn_mean
                vn_accum += float(vn_mean.detach().item()) / (1.0 if vn_micro_only_last else grad_accum)
                if "erank" in v_stats:
                    vn_erank_last = v_stats["erank"]

            total_loss.backward()

        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item())
        for opt in optimizers:
            opt.step()
            opt.zero_grad(set_to_none=True)

        if device.type == "cuda":
            torch.cuda.synchronize()
        step_dt = time.perf_counter() - t0
        train_time_s += step_dt

        if not math.isfinite(ce_accum):
            raise RuntimeError(f"Non-finite train loss at step {step}: {ce_accum}")

        do_eval = (step % eval_every == 0) or (step == total_steps)
        early_rank_steps = {5, 10, 20, 40}
        do_rank = (step % rank_eval_every == 0) or (step == total_steps)
        do_early_rank = (not do_eval) and (step in early_rank_steps) and (total_steps >= 100)
        rec: Dict[str, Any] = {
            "step": step,
            "tokens": step * tokens_per_step,
            "train_time_s": round(train_time_s, 3),
            "step_ms": round(step_dt * 1000.0, 2),
            "tok_per_s": round(tokens_per_step / max(step_dt, 1e-6), 1),
            "train_ce": round(ce_accum, 5),
            "vn_loss": round(vn_accum, 5),
            "vn_lambda": round(cur_lam, 6),
            "vn_erank": round(vn_erank_last, 2),
            "grad_norm": round(grad_norm, 4),
            "lr_mult": round(lr_mult, 4),
        }

        if do_early_rank:
            _, ranks = evaluate_val(raw_model, val_loader, 1, device, use_amp, measure_ranks=True)
            if ranks is not None:
                rank_history.append({
                    "step": step,
                    "train_time_s": round(train_time_s, 3),
                    "val_loss": None,
                    "layers": ranks,
                })
                rec["erank_L0_l2"] = round(ranks["L0"]["erank_l2"], 2)
                rec["erank_L5_l2"] = round(ranks["L5"]["erank_l2"], 2)
                rec["erank_L11_l2"] = round(ranks["L11"]["erank_l2"], 2)
                rec["erank_final_l2"] = round(ranks["final"]["erank_l2"], 2)
                rec["erank_final_raw"] = round(ranks["final"]["erank_raw"], 2)
                rec["aniso_L5"] = round(ranks["L5"]["aniso"], 4)
                rec["aniso_final"] = round(ranks["final"]["aniso"], 4)

        if do_eval:
            val_loss, ranks = evaluate_val(
                raw_model, val_loader, val_batches, device, use_amp, measure_ranks=do_rank
            )
            rec["val_loss"] = round(val_loss, 5)
            if val_loss < best_val:
                best_val = val_loss
            for thr in thresholds:
                k_thr = f"{thr:.2f}"
                if k_thr not in crossed and val_loss <= thr:
                    crossed[k_thr] = {
                        "step": step,
                        "train_time_s": round(train_time_s, 3),
                        "tokens": step * tokens_per_step,
                    }
            if ranks is not None:
                rank_history.append({
                    "step": step,
                    "train_time_s": round(train_time_s, 3),
                    "val_loss": round(val_loss, 5),
                    "layers": ranks,
                })
                # Flatten summary rank metrics into history record too
                rec["erank_L0_l2"] = round(ranks["L0"]["erank_l2"], 2)
                rec["erank_L5_l2"] = round(ranks["L5"]["erank_l2"], 2)
                rec["erank_L11_l2"] = round(ranks["L11"]["erank_l2"], 2)
                rec["erank_final_l2"] = round(ranks["final"]["erank_l2"], 2)
                rec["erank_final_raw"] = round(ranks["final"]["erank_raw"], 2)
                rec["aniso_L5"] = round(ranks["L5"]["aniso"], 4)
                rec["aniso_final"] = round(ranks["final"]["aniso"], 4)

            print(
                f"[step {step:4d}/{total_steps}] time={train_time_s:6.1f}s "
                f"({step_dt*1000:5.1f}ms) ce={ce_accum:.4f} val={val_loss:.4f} "
                f"vn_erank={vn_erank_last:5.1f} lam={cur_lam:.4g}",
                flush=True,
            )
        elif step <= 10 or step % 25 == 0:
            print(
                f"[step {step:4d}/{total_steps}] time={train_time_s:6.1f}s "
                f"({step_dt*1000:5.1f}ms) ce={ce_accum:.4f} vn_erank={vn_erank_last:5.1f}",
                flush=True,
            )

        history.append(rec)

    step_times = [r["step_ms"] for r in history if "step_ms" in r and r["step"] > 5]
    median_step_ms = sorted(step_times)[len(step_times) // 2] if step_times else 0.0

    result = {
        "name": cfg.get("name", "unnamed"),
        "config": cfg,
        "summary": {
            "final_val_loss": history[-1].get("val_loss", best_val),
            "best_val_loss": round(best_val, 5),
            "total_train_time_s": round(train_time_s, 3),
            "median_step_ms": round(median_step_ms, 2),
            "tokens_seen": total_steps * tokens_per_step,
            "crossed": crossed,
        },
        "history": history,
        "rank_history": rank_history,
    }

    out_path = cfg.get("out_path")
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(result, indent=2))
    return result
