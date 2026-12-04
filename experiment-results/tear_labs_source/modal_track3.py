"""Modal 4xH100 runner for Modded-NanoGPT Track 3 (Konstantin Mishchenko PR #323 baseline + VN & ActWhiten)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import modal

HERE = Path(__file__).resolve().parent

app = modal.App("vn-nanogpt-track3")

data_vol = modal.Volume.from_name("vn-nanogpt-data", create_if_missing=True)
runs_vol = modal.Volume.from_name("vn-nanogpt-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "numpy>=1.26",
        "huggingface_hub>=0.26",
    )
    .add_local_file(HERE / "vn_reg.py", "/root/vn_reg.py")
    .add_local_file(HERE / "track3_train.py", "/root/track3_train.py")
)

TRACKIO_PROJECT = "vn-nanogpt-track3"


@app.function(
    image=image,
    gpu="H100:4",
    cpu=16,
    memory=65536,
    timeout=3600,
    retries=0,
    volumes={"/data": data_vol, "/runs": runs_vol},
)
def run_track3_arm(arm_cfg: Dict[str, Any]) -> Dict[str, Any]:
    name = arm_cfg["name"]
    out_json = f"/runs/track3/{name}.json"
    cmd = [
        "torchrun",
        "--standalone",
        "--nproc_per_node=4",
        "/root/track3_train.py",
        "--name",
        name,
        "--data-dir",
        "/data/fineweb10B",
        "--out-json",
        out_json,
        "--mode",
        str(arm_cfg["mode"]),
        "--train-steps",
        str(arm_cfg.get("train_steps", 3250)),
        "--seed",
        str(arm_cfg.get("seed", 1337)),
        "--muon-lr",
        str(arm_cfg.get("muon_lr", 0.025)),
        "--muon-wd",
        str(arm_cfg.get("muon_wd", 0.05)),
        "--cooldown-frac",
        str(arm_cfg.get("cooldown_frac", 0.7)),
        "--vn-mode",
        str(arm_cfg.get("vn_mode", "vn")),
        "--vn-lambda",
        str(arm_cfg.get("vn_lambda", 5e-3)),
        "--vn-schedule",
        str(arm_cfg.get("vn_schedule", "cosine_decay")),
        "--vn-decay-frac",
        str(arm_cfg.get("vn_decay_frac", 0.20)),
        "--vn-subsample",
        str(arm_cfg.get("vn_subsample", 4096)),
        "--refresh-interval",
        str(arm_cfg.get("refresh_interval", 32)),
        "--precond-ema",
        str(arm_cfg.get("precond_ema", 0.05)),
        "--precond-damping",
        str(arm_cfg.get("precond_damping", 0.2)),
        "--precond-power",
        str(arm_cfg.get("precond_power", 1.0)),
        "--left-power",
        str(arm_cfg.get("left_power", 0.0)),
        "--right-grad-power",
        str(arm_cfg.get("right_grad_power", 0.0)),
        "--wn-init-alpha",
        str(arm_cfg.get("wn_init_alpha", 0.5)),
        "--wn-alpha-lr",
        str(arm_cfg.get("wn_alpha_lr", 0.05)),
        "--wn-power",
        str(arm_cfg.get("wn_power", 0.25)),
        "--wn-freeze-frac",
        str(arm_cfg.get("wn_freeze_frac", 0.85)),
    ]
    if arm_cfg.get("per_module_lr", False):
        cmd.append("--per-module-lr")
    if arm_cfg.get("precond_center", False):
        cmd.append("--precond-center")
    if arm_cfg.get("wn_fixed_alpha", False):
        cmd.append("--wn-fixed-alpha")

    print(f"Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Arm {name} failed with exit code {proc.returncode}")

    runs_vol.commit()
    return json.loads(Path(out_json).read_text())


def _log_to_local_trackio(res: Dict[str, Any], json_path: Path) -> None:
    trackio_py = Path("/home/lev/.local/share/pipx/venvs/trackio/bin/python")
    if not trackio_py.exists():
        return
    script = (
        "import json, sys, trackio\n"
        "d = json.load(open(sys.argv[1]))\n"
        "cfg = {k: v for k, v in d['config'].items() if k not in ('out_json', 'data_dir')}\n"
        "trackio.init(project=sys.argv[2], name=d['name'], config=cfg)\n"
        "for rec in d['history']:\n"
        "    step = int(rec['step'])\n"
        "    m = {k: v for k, v in rec.items() if k != 'step' and isinstance(v, (int, float))}\n"
        "    if m:\n"
        "        trackio.log(m, step=step)\n"
        "trackio.finish()\n"
    )
    proc = subprocess.run([str(trackio_py), "-c", script, str(json_path), TRACKIO_PROJECT], capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[warn] trackio log failed for {res['name']}: {proc.stderr.strip()}", flush=True)


def build_arms(stage: str) -> List[Dict[str, Any]]:
    if stage == "smoke":
        return [
            {"name": "t3-smoke-base", "mode": "baseline", "train_steps": 40},
            {"name": "t3-smoke-actwhiten-vn", "mode": "actwhiten_vn", "train_steps": 40, "refresh_interval": 16},
        ]
    if stage == "full":
        return [
            # 0. Exact Konstantin Mishchenko PR #323 baseline (3250 steps -> ~3.2787)
            {
                "name": "t3-konstmish-base",
                "mode": "baseline",
                "train_steps": 3250,
            },
            # 1. Konstantin baseline + centered all-12-layer VN (early decay20 = first 650 steps)
            {
                "name": "t3-konstmish-vn-ctr-decay20",
                "mode": "vn",
                "train_steps": 3250,
                "vn_lambda": 5e-3,
                "vn_schedule": "cosine_decay",
                "vn_decay_frac": 0.20,
            },
            # 2. Konstantin baseline + Activation-Covariance Right-Preconditioned Muon (Newton-Muon on PR #323)
            {
                "name": "t3-konstmish-actwhiten-r32",
                "mode": "actwhiten",
                "train_steps": 3250,
                "refresh_interval": 32,
                "precond_ema": 0.05,
                "precond_damping": 0.2,
            },
            # 3. Konstantin baseline + CENTERED Activation-Covariance Right-Preconditioned Muon (our centering insight + Newton-Muon + PR #323)
            {
                "name": "t3-konstmish-actwhiten-ctr-r32",
                "mode": "actwhiten",
                "train_steps": 3250,
                "refresh_interval": 32,
                "precond_ema": 0.05,
                "precond_damping": 0.2,
                "precond_center": True,
            },
            # 4. Konstantin baseline + BOTH Centered Activation-Covariance Whitening AND centered all-12-layer VN (decay20)
            {
                "name": "t3-konstmish-actwhiten-plus-vn",
                "mode": "actwhiten_vn",
                "train_steps": 3250,
                "vn_lambda": 1e-2,
                "vn_schedule": "cosine_decay",
                "vn_decay_frac": 0.20,
                "refresh_interval": 32,
                "precond_ema": 0.05,
                "precond_damping": 0.2,
                "precond_center": True,
            },
        ]
    if stage == "lr_sweep":
        return [
            # Matched high-LR control (Konstantin PR #323 at lr=0.035, NO internal whitening)
            {
                "name": "t3-base-lr035",
                "mode": "baseline",
                "train_steps": 3250,
                "muon_lr": 0.035,
                "muon_wd": 0.05,
            },
            # Internal activation whitening (A^-1) + higher Muon LR 0.035
            {
                "name": "t3-actwhiten-lr035-p1",
                "mode": "actwhiten",
                "train_steps": 3250,
                "muon_lr": 0.035,
                "muon_wd": 0.05,
                "refresh_interval": 32,
                "precond_ema": 0.05,
                "precond_damping": 0.2,
                "precond_power": 1.0,
            },
            # Internal activation whitening (A^-1) + aggressive Muon LR 0.045
            {
                "name": "t3-actwhiten-lr045-p1",
                "mode": "actwhiten",
                "train_steps": 3250,
                "muon_lr": 0.045,
                "muon_wd": 0.05,
                "refresh_interval": 32,
                "precond_ema": 0.05,
                "precond_damping": 0.2,
                "precond_power": 1.0,
            },
            # Exact square-root whitening (A^-0.5) + higher Muon LR 0.035
            {
                "name": "t3-actwhiten-lr035-p05",
                "mode": "actwhiten",
                "train_steps": 3250,
                "muon_lr": 0.035,
                "muon_wd": 0.05,
                "refresh_interval": 32,
                "precond_ema": 0.05,
                "precond_damping": 0.2,
                "precond_power": 0.5,
            },
            # Stronger/fresher whitening (refresh=16, ema=0.10, damping=0.1) + lr=0.035, wd=0.04
            {
                "name": "t3-actwhiten-lr035-r16-d01",
                "mode": "actwhiten",
                "train_steps": 3250,
                "muon_lr": 0.035,
                "muon_wd": 0.04,
                "refresh_interval": 16,
                "precond_ema": 0.10,
                "precond_damping": 0.1,
                "precond_power": 1.0,
            },
        ]
    if stage == "p05_sweetspot":
        return [
            # 1. Pure A^-0.5 vs A^-1 head-to-head at Konstantin's exact lr=0.025, wd=0.05, r=32, d=0.2
            {
                "name": "t3-actwhiten-lr025-p05-r32-d02",
                "mode": "actwhiten",
                "train_steps": 3250,
                "muon_lr": 0.025,
                "muon_wd": 0.05,
                "refresh_interval": 32,
                "precond_ema": 0.05,
                "precond_damping": 0.2,
                "precond_power": 0.5,
            },
            # 2. A^-0.5 + fresher/sharper whitening (r=16, ema=0.10, d=0.1) at optimal lr=0.025, wd=0.05
            {
                "name": "t3-actwhiten-lr025-p05-r16-d01",
                "mode": "actwhiten",
                "train_steps": 3250,
                "muon_lr": 0.025,
                "muon_wd": 0.05,
                "refresh_interval": 16,
                "precond_ema": 0.10,
                "precond_damping": 0.1,
                "precond_power": 0.5,
            },
            # 3. Higher LR (0.030) with fixed lr*wd=0.00126 (wd=0.042) + A^-0.5 + r=16, d=0.1
            {
                "name": "t3-actwhiten-lr030-wd042-p05-r16",
                "mode": "actwhiten",
                "train_steps": 3250,
                "muon_lr": 0.030,
                "muon_wd": 0.042,
                "refresh_interval": 16,
                "precond_ema": 0.10,
                "precond_damping": 0.1,
                "precond_power": 0.5,
            },
            # 4. Quarter-root A^-0.25 (Shampoo root) + r=16, d=0.1 at lr=0.025, wd=0.05
            {
                "name": "t3-actwhiten-lr025-p025-r16-d01",
                "mode": "actwhiten",
                "train_steps": 3250,
                "muon_lr": 0.025,
                "muon_wd": 0.05,
                "refresh_interval": 16,
                "precond_ema": 0.10,
                "precond_damping": 0.1,
                "precond_power": 0.25,
            },
        ]
    if stage == "kfac_and_damp":
        return [
            # 1. Higher damping (d=0.4) on our winning A^-0.5 right-whitener
            {
                "name": "t3-actwhiten-p05-r32-d04",
                "mode": "actwhiten",
                "train_steps": 3250,
                "muon_lr": 0.025,
                "muon_wd": 0.05,
                "refresh_interval": 32,
                "precond_ema": 0.05,
                "precond_damping": 0.4,
                "precond_power": 0.5,
            },
            # 2. Per-module LR split (0.8x qkv, 1.0x o, 1.2x mlp) on A^-0.5 right-whitener
            {
                "name": "t3-actwhiten-p05-r32-permod",
                "mode": "actwhiten",
                "train_steps": 3250,
                "muon_lr": 0.025,
                "muon_wd": 0.05,
                "refresh_interval": 32,
                "precond_ema": 0.05,
                "precond_damping": 0.2,
                "precond_power": 0.5,
                "per_module_lr": True,
            },
            # 3. Bilateral K-FAC-Muon: L^(-0.25) * G * A^(-0.25) -> Muon NS (gentle quarter-root each side)
            {
                "name": "t3-bilateral-L025-A025-r32",
                "mode": "actwhiten",
                "train_steps": 3250,
                "muon_lr": 0.025,
                "muon_wd": 0.05,
                "refresh_interval": 32,
                "precond_ema": 0.05,
                "precond_damping": 0.2,
                "precond_power": 0.25,
                "left_power": 0.25,
            },
            # 4. Bilateral K-FAC-Muon: L^(-0.5) * G * A^(-0.5) -> Muon NS (full square-root each side)
            {
                "name": "t3-bilateral-L05-A05-r32",
                "mode": "actwhiten",
                "train_steps": 3250,
                "muon_lr": 0.025,
                "muon_wd": 0.05,
                "refresh_interval": 32,
                "precond_ema": 0.05,
                "precond_damping": 0.2,
                "precond_power": 0.5,
                "left_power": 0.5,
            },
        ]
    if stage == "bilateral_permod":
        return [
            # 1. Clean attribution control: PR #323 baseline + per-module LR ONLY (no whitening)
            {
                "name": "t3-base-permod",
                "mode": "baseline",
                "train_steps": 3250,
                "muon_lr": 0.025,
                "muon_wd": 0.05,
                "per_module_lr": True,
            },
            # 2. Combined hero at 3250 (seed 1337): Bilateral L^(-0.25) * G * A^(-0.25) + per-module LR
            {
                "name": "t3-bilateral-L025-A025-permod",
                "mode": "actwhiten",
                "train_steps": 3250,
                "muon_lr": 0.025,
                "muon_wd": 0.05,
                "refresh_interval": 32,
                "precond_ema": 0.05,
                "precond_damping": 0.2,
                "precond_power": 0.25,
                "left_power": 0.25,
                "per_module_lr": True,
            },
            # 3. Direct 3175-step speedrun test (seed 1337): 75 steps faster than PR #323!
            {
                "name": "t3-bilateral-permod-3175-s1337",
                "mode": "actwhiten",
                "train_steps": 3175,
                "seed": 1337,
                "muon_lr": 0.025,
                "muon_wd": 0.05,
                "refresh_interval": 32,
                "precond_ema": 0.05,
                "precond_damping": 0.2,
                "precond_power": 0.25,
                "left_power": 0.25,
                "per_module_lr": True,
            },
            # 4. Second independent seed (seed 42) at 3175 steps
            {
                "name": "t3-bilateral-permod-3175-s42",
                "mode": "actwhiten",
                "train_steps": 3175,
                "seed": 42,
                "muon_lr": 0.025,
                "muon_wd": 0.05,
                "refresh_interval": 32,
                "precond_ema": 0.05,
                "precond_damping": 0.2,
                "precond_power": 0.25,
                "left_power": 0.25,
                "per_module_lr": True,
            },
        ]
    if stage == "wn_3250":
        return [
            # 1. Learnable WhitenNorm (alpha_lr=0.05, init 0.5, p=0.25, zero-jump comp) — full 3250 steps
            {
                "name": "t3-wn-learn-fast-p025",
                "mode": "whitennorm",
                "train_steps": 3250,
                "seed": 1337,
                "wn_init_alpha": 0.5,
                "wn_alpha_lr": 0.05,
                "wn_power": 0.25,
                "refresh_interval": 32,
                "precond_ema": 0.05,
                "precond_damping": 0.2,
            },
            # 2. Learnable WhitenNorm with slow alpha_lr=0.005 (gives weights time to adapt!) — full 3250 steps
            {
                "name": "t3-wn-learn-slow-p025",
                "mode": "whitennorm",
                "train_steps": 3250,
                "seed": 1337,
                "wn_init_alpha": 0.5,
                "wn_alpha_lr": 0.005,
                "wn_power": 0.25,
                "refresh_interval": 32,
                "precond_ema": 0.05,
                "precond_damping": 0.2,
            },
            # 3. Fixed full WhitenNorm (alpha=1.0 locked, p=0.25, zero-jump comp) — full 3250 steps
            {
                "name": "t3-wn-fixed-a1-p025",
                "mode": "whitennorm",
                "train_steps": 3250,
                "seed": 1337,
                "wn_init_alpha": 1.0,
                "wn_fixed_alpha": True,
                "wn_power": 0.25,
                "refresh_interval": 32,
                "precond_ema": 0.05,
                "precond_damping": 0.2,
            },
            # 4. Pure Shampoo-Muon control (L^-0.25 * G * R^-0.25 with R=G^T G, + permod) vs our A=X^T X hero!
            {
                "name": "t3-shampoo-L025-R025-permod",
                "mode": "shampoo_muon",
                "train_steps": 3250,
                "seed": 1337,
                "refresh_interval": 32,
                "precond_ema": 0.05,
                "precond_damping": 0.2,
                "left_power": 0.25,
                "right_grad_power": 0.25,
                "per_module_lr": True,
            },
        ]
    raise ValueError(f"Unknown stage: {stage!r}")


@app.local_entrypoint()
def main(stage: str = "smoke", arms: str = ""):
    cfgs = build_arms(stage)
    if arms:
        wanted = {a.strip() for a in arms.split(",") if a.strip()}
        cfgs = [c for c in cfgs if c["name"] in wanted]
    out_dir = HERE / "runs" / "track3" / stage
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Launching {len(cfgs)} Track 3 arms on 4xH100 each: {[c['name'] for c in cfgs]}", flush=True)
    results = list(run_track3_arm.map(cfgs))

    print("\n=== TRACK 3 SUMMARY ===")
    for res in results:
        out_file = out_dir / f"{res['name']}.json"
        out_file.write_text(json.dumps(res, indent=2))
        _log_to_local_trackio(res, out_file)
        s = res["summary"]
        print(
            f"{res['name']:36s} final_val={s['final_val_loss']:.5f} "
            f"best_val={s['best_val_loss']:.5f} time={s['total_train_time_s']:6.1f}s "
            f"crossed_328={s['crossed_328']}"
        )
