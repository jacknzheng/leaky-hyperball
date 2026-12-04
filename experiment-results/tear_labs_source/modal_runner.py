"""Modal H100 runner for vn-nanogpt-speedrun (Stages 0, 1, 2 + smoke)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import modal

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

app = modal.App("vn-nanogpt-speedrun")

data_vol = modal.Volume.from_name("vn-nanogpt-data", create_if_missing=True)
runs_vol = modal.Volume.from_name("vn-nanogpt-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "numpy>=1.26",
        "huggingface_hub>=0.26",
    )
    .add_local_python_source("vn_reg", "muon", "model", "data", "train")
)

TRACKIO_PROJECT = "vn-nanogpt-speedrun"


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=1200,
    volumes={"/data": data_vol},
)
def download_fineweb(num_train_shards: int = 8) -> Dict[str, Any]:
    """Download kjj0/fineweb10B-gpt2 val + N train shards onto persistent Modal volume."""
    from huggingface_hub import hf_hub_download

    out_dir = Path("/data/fineweb10B")
    out_dir.mkdir(parents=True, exist_ok=True)
    files = ["fineweb_val_000000.bin"] + [
        f"fineweb_train_{i:06d}.bin" for i in range(1, num_train_shards + 1)
    ]
    downloaded = []
    for fname in files:
        dest = out_dir / fname
        if dest.exists() and dest.stat().st_size == 200001024:
            print(f"[cached] {fname}", flush=True)
            downloaded.append(fname)
            continue
        print(f"[downloading] {fname} ...", flush=True)
        hf_hub_download(
            repo_id="kjj0/fineweb10B-gpt2",
            repo_type="dataset",
            filename=fname,
            local_dir=str(out_dir),
        )
        downloaded.append(fname)
    data_vol.commit()
    return {"files": downloaded, "count": len(downloaded)}


@app.function(
    image=image,
    gpu="H100",
    cpu=8,
    memory=32768,
    timeout=3600,
    retries=0,
    volumes={"/data": data_vol, "/runs": runs_vol},
)
def run_arm_remote(cfg: Dict[str, Any]) -> Dict[str, Any]:
    from train import run_experiment

    cfg = dict(cfg)
    cfg["data_dir"] = "/data/fineweb10B"
    stage = cfg.get("stage", "misc")
    name = cfg["name"]
    cfg["out_path"] = f"/runs/{stage}/{name}.json"
    res = run_experiment(cfg)
    runs_vol.commit()
    return res


def _log_to_local_trackio(res: Dict[str, Any], json_path: Path) -> None:
    """Log finished run metrics to local Trackio server via pipx trackio venv."""
    import subprocess

    trackio_py = Path("/home/lev/.local/share/pipx/venvs/trackio/bin/python")
    if not trackio_py.exists():
        return
    script = (
        "import json, sys, trackio\n"
        "d = json.load(open(sys.argv[1]))\n"
        "cfg = {k: v for k, v in d['config'].items() if k not in ('out_path', 'data_dir')}\n"
        "trackio.init(project=sys.argv[2], name=d['name'], config=cfg)\n"
        "for rec in d['history']:\n"
        "    step = int(rec['step'])\n"
        "    m = {k: v for k, v in rec.items() if k != 'step' and isinstance(v, (int, float))}\n"
        "    if m:\n"
        "        trackio.log(m, step=step)\n"
        "trackio.finish()\n"
    )
    proc = subprocess.run(
        [str(trackio_py), "-c", script, str(json_path), TRACKIO_PROJECT],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(f"[warn] trackio log failed for {res['name']}: {proc.stderr.strip()}", flush=True)


def _base_cfg(stage: str, name: str, **overrides: Any) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "stage": stage,
        "name": name,
        "seed": 1337,
        "batch_size": 32,
        "seq_len": 1024,
        "grad_accum": 8,  # 262,144 tokens/step
        "total_steps": 1000,  # 262.1M tokens (~7-9 min on 1xH100)
        "eval_every": 50,
        "rank_eval_every": 100,
        "val_batches": 64,  # 2.09M val tokens
        "compile": True,
        "optimizer": "muon",
        "muon_lr": 0.05,
        "embed_lr": 0.3,
        "head_lr": 0.004,
        "scalar_lr": 0.04,
        "adam_lr": 1.5e-3,
        "adam_wd": 0.1,
        "warmup_steps": 20,
        "cooldown_frac": 0.4,
        "vn_mode": "none",
        "vn_lambda": 0.0,
        "vn_layers": "none",
        "vn_every_k": 1,
        "vn_subsample": 4096,
        "vn_center": False,
        "vn_schedule": "constant",
        "vn_decay_frac": 0.5,
        "vn_use_projector": False,
        "vn_last_micro_only": True,
    }
    cfg.update(overrides)
    return cfg


def build_stage_configs(stage: str) -> List[Dict[str, Any]]:
    if stage == "smoke":
        return [
            _base_cfg("smoke", "smoke-muon-base", total_steps=40, eval_every=20, rank_eval_every=20, val_batches=8),
            _base_cfg(
                "smoke",
                "smoke-muon-vn-L5",
                total_steps=40,
                eval_every=20,
                rank_eval_every=20,
                val_batches=8,
                vn_mode="vn",
                vn_lambda=0.005,
                vn_layers="L5",
            ),
            _base_cfg(
                "smoke",
                "smoke-adamw-base",
                optimizer="adamw",
                total_steps=40,
                eval_every=20,
                rank_eval_every=20,
                val_batches=8,
            ),
        ]

    if stage == "stage0":
        return [
            _base_cfg("stage0", "s0-muon-base"),
            _base_cfg("stage0", "s0-adamw-base", optimizer="adamw"),
        ]

    if stage == "stage01":
        # Combined Stage 0 baselines + Stage 1 signal sweep in one parallel 8-container wave (~10 min wall-clock)
        return [
            _base_cfg("stage01", "s0-muon-base"),
            _base_cfg("stage01", "s0-adamw-base", optimizer="adamw", adam_lr=2e-3),
            _base_cfg("stage01", "s1-muon-vn-L5-lam5e3", vn_mode="vn", vn_lambda=5e-3, vn_layers="L5"),
            _base_cfg(
                "stage01",
                "s1-muon-vn-L5-lam5e3-decay50",
                vn_mode="vn",
                vn_lambda=5e-3,
                vn_layers="L5",
                vn_schedule="cosine_decay",
                vn_decay_frac=0.5,
            ),
            _base_cfg(
                "stage01",
                "s1-muon-vn-L5-lam2e2-decay50",
                vn_mode="vn",
                vn_lambda=2e-2,
                vn_layers="L5",
                vn_schedule="cosine_decay",
                vn_decay_frac=0.5,
            ),
            _base_cfg(
                "stage01",
                "s1-muon-vn-L5L9-lam5e3-decay50",
                vn_mode="vn",
                vn_lambda=5e-3,
                vn_layers="L5,L9",
                vn_schedule="cosine_decay",
                vn_decay_frac=0.5,
            ),
            _base_cfg(
                "stage01",
                "s1-muon-vn-final-lam5e3-decay50",
                vn_mode="vn",
                vn_lambda=5e-3,
                vn_layers="final",
                vn_schedule="cosine_decay",
                vn_decay_frac=0.5,
            ),
            _base_cfg(
                "stage01",
                "s1-adamw-vn-L5-lam5e3-decay50",
                optimizer="adamw",
                adam_lr=2e-3,
                vn_mode="vn",
                vn_lambda=5e-3,
                vn_layers="L5",
                vn_schedule="cosine_decay",
                vn_decay_frac=0.5,
            ),
        ]

    if stage == "stage1":
        # Focused Stage 1 step-count signal sweep (both Muon + AdamW control, constant vs decay, mid vs final)
        return [
            _base_cfg("stage1", "s1-muon-vn-L5-lam1e3", vn_mode="vn", vn_lambda=1e-3, vn_layers="L5"),
            _base_cfg("stage1", "s1-muon-vn-L5-lam5e3", vn_mode="vn", vn_lambda=5e-3, vn_layers="L5"),
            _base_cfg("stage1", "s1-muon-vn-L5-lam2e2", vn_mode="vn", vn_lambda=2e-2, vn_layers="L5"),
            _base_cfg(
                "stage1",
                "s1-muon-vn-L5-lam5e3-decay50",
                vn_mode="vn",
                vn_lambda=5e-3,
                vn_layers="L5",
                vn_schedule="cosine_decay",
                vn_decay_frac=0.5,
            ),
            _base_cfg("stage1", "s1-muon-vn-L5L9-lam5e3", vn_mode="vn", vn_lambda=5e-3, vn_layers="L5,L9"),
            _base_cfg(
                "stage1",
                "s1-muon-vn-final-lam5e3-decay50",
                vn_mode="vn",
                vn_lambda=5e-3,
                vn_layers="final",
                vn_schedule="cosine_decay",
                vn_decay_frac=0.5,
            ),
            _base_cfg(
                "stage1",
                "s1-adamw-vn-L5-lam5e3-decay50",
                optimizer="adamw",
                vn_mode="vn",
                vn_lambda=5e-3,
                vn_layers="L5",
                vn_schedule="cosine_decay",
                vn_decay_frac=0.5,
            ),
        ]

    if stage == "stage3_full":
        # Centered all-12-layer VN ALL THE WAY (constant, turned up 5e-3 -> 5e-2) + Higher Muon LR (0.08) + matched control
        return [
            _base_cfg(
                "stage3_full",
                "s3-muon-lr08-base",
                muon_lr=0.08,
            ),
            _base_cfg(
                "stage3_full",
                "s3-muon-lr05-vn-all-ctr-const-5e3",
                muon_lr=0.05,
                vn_mode="vn",
                vn_lambda=5e-3,
                vn_layers="all",
                vn_center=True,
                vn_schedule="constant",
            ),
            _base_cfg(
                "stage3_full",
                "s3-muon-lr05-vn-all-ctr-const-2e2",
                muon_lr=0.05,
                vn_mode="vn",
                vn_lambda=2e-2,
                vn_layers="all",
                vn_center=True,
                vn_schedule="constant",
            ),
            _base_cfg(
                "stage3_full",
                "s3-muon-lr05-vn-all-ctr-const-5e2",
                muon_lr=0.05,
                vn_mode="vn",
                vn_lambda=5e-2,
                vn_layers="all",
                vn_center=True,
                vn_schedule="constant",
            ),
            _base_cfg(
                "stage3_full",
                "s3-muon-lr08-vn-all-ctr-const-2e2",
                muon_lr=0.08,
                vn_mode="vn",
                vn_lambda=2e-2,
                vn_layers="all",
                vn_center=True,
                vn_schedule="constant",
            ),
            _base_cfg(
                "stage3_full",
                "s3-muon-lr08-renyi2-all-ctr-const-2e2",
                muon_lr=0.08,
                vn_mode="renyi2",
                vn_lambda=2e-2,
                vn_layers="all",
                vn_center=True,
                vn_schedule="constant",
            ),
        ]

    if stage == "stage2_all":
        # Every-layer VN + early-only (step 150) cutoff + fast Renyi-2 + centered + final-only early cutoff
        return [
            _base_cfg(
                "stage2_all",
                "s2-muon-vn-all-lam5e3-decay15",
                vn_mode="vn",
                vn_lambda=5e-3,
                vn_layers="all",
                vn_schedule="cosine_decay",
                vn_decay_frac=0.15,
            ),
            _base_cfg(
                "stage2_all",
                "s2-muon-vn-all-lam2e2-decay15",
                vn_mode="vn",
                vn_lambda=2e-2,
                vn_layers="all",
                vn_schedule="cosine_decay",
                vn_decay_frac=0.15,
            ),
            _base_cfg(
                "stage2_all",
                "s2-muon-vn-all-lam5e3-decay50",
                vn_mode="vn",
                vn_lambda=5e-3,
                vn_layers="all",
                vn_schedule="cosine_decay",
                vn_decay_frac=0.50,
            ),
            _base_cfg(
                "stage2_all",
                "s2-muon-renyi2-all-lam5e3-decay15",
                vn_mode="renyi2",
                vn_lambda=5e-3,
                vn_layers="all",
                vn_schedule="cosine_decay",
                vn_decay_frac=0.15,
            ),
            _base_cfg(
                "stage2_all",
                "s2-muon-vn-all-lam5e3-ctr-decay15",
                vn_mode="vn",
                vn_lambda=5e-3,
                vn_layers="all",
                vn_center=True,
                vn_schedule="cosine_decay",
                vn_decay_frac=0.15,
            ),
            _base_cfg(
                "stage2_all",
                "s2-muon-vn-final-lam5e3-decay15",
                vn_mode="vn",
                vn_lambda=5e-3,
                vn_layers="final",
                vn_schedule="cosine_decay",
                vn_decay_frac=0.15,
            ),
        ]

    if stage == "stage2":
        # Wall-clock & variant ablations (fast Renyi-2, periodic every_k=4, centering, projector, rotation)
        return [
            _base_cfg(
                "stage2",
                "s2-muon-renyi2-L5-lam5e3-decay50",
                vn_mode="renyi2",
                vn_lambda=5e-3,
                vn_layers="L5",
                vn_schedule="cosine_decay",
                vn_decay_frac=0.5,
            ),
            _base_cfg(
                "stage2",
                "s2-muon-vn-L5-lam5e3-k4-decay50",
                vn_mode="vn",
                vn_lambda=5e-3,
                vn_layers="L5",
                vn_every_k=4,
                vn_schedule="cosine_decay",
                vn_decay_frac=0.5,
            ),
            _base_cfg(
                "stage2",
                "s2-muon-vn-L5-lam5e3-centered-decay50",
                vn_mode="vn",
                vn_lambda=5e-3,
                vn_layers="L5",
                vn_center=True,
                vn_schedule="cosine_decay",
                vn_decay_frac=0.5,
            ),
            _base_cfg(
                "stage2",
                "s2-muon-vn-rotate-lam5e3-decay50",
                vn_mode="vn",
                vn_lambda=5e-3,
                vn_layers="rotate",
                vn_schedule="cosine_decay",
                vn_decay_frac=0.5,
            ),
        ]

    raise ValueError(f"Unknown stage: {stage!r}")


@app.local_entrypoint()
def main(stage: str = "smoke", shards: int = 8, arms: str = ""):
    if stage == "data":
        info = download_fineweb.remote(num_train_shards=shards)
        print(json.dumps(info, indent=2))
        return

    cfgs = build_stage_configs(stage)
    if arms:
        wanted = {a.strip() for a in arms.split(",") if a.strip()}
        cfgs = [c for c in cfgs if c["name"] in wanted]
        if not cfgs:
            raise ValueError(f"No matching arms for {arms!r}")

    out_dir = HERE / "runs" / stage
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Launching {len(cfgs)} arms in parallel for stage={stage}: {[c['name'] for c in cfgs]}", flush=True)
    results = list(run_arm_remote.map(cfgs))

    summary_rows = []
    for res in results:
        out_file = out_dir / f"{res['name']}.json"
        out_file.write_text(json.dumps(res, indent=2))
        _log_to_local_trackio(res, out_file)
        s = res["summary"]
        summary_rows.append((res["name"], s["final_val_loss"], s["best_val_loss"], s["total_train_time_s"], s["median_step_ms"], s["crossed"]))

    print("\n=== SUMMARY ===")
    for name, fval, bval, t_s, ms, crossed in summary_rows:
        print(f"{name:40s} final_val={fval:.4f} best_val={bval:.4f} time={t_s:6.1f}s step={ms:5.1f}ms crossed={crossed}")
