"""Modal 1xH100 runner for WhitenNorm (learnable-strength RMSNorm + whitening)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import modal

HERE = Path(__file__).resolve().parent
app = modal.App("vn-nanogpt-whitennorm")

data_vol = modal.Volume.from_name("vn-nanogpt-data", create_if_missing=True)
runs_vol = modal.Volume.from_name("vn-nanogpt-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "numpy>=1.26")
    .add_local_python_source("data", "muon", "whitennorm")
)

TRACKIO_PROJECT = "vn-nanogpt-whitennorm"


@app.function(
    image=image,
    gpu="H100",
    cpu=8,
    memory=32768,
    timeout=3600,
    retries=0,
    volumes={"/data": data_vol, "/runs": runs_vol},
)
def run_wn_remote(cfg: Dict[str, Any]) -> Dict[str, Any]:
    from whitennorm import run_whitennorm_experiment

    cfg = dict(cfg)
    cfg["data_dir"] = "/data/fineweb10B"
    cfg["out_path"] = f"/runs/whitennorm/{cfg['name']}.json"
    res = run_whitennorm_experiment(cfg)
    runs_vol.commit()
    return res


def _log_trackio(res: Dict[str, Any], json_path: Path) -> None:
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
    subprocess.run([str(trackio_py), "-c", script, str(json_path), TRACKIO_PROJECT], capture_output=True, text=True)


def build_arms() -> List[Dict[str, Any]]:
    base = dict(
        seed=1337,
        batch_size=32,
        seq_len=1024,
        grad_accum=8,
        total_steps=1000,
        eval_every=50,
        val_batches=64,
        cooldown_frac=0.5,
        wn_refresh=32,
        wn_damping=0.2,
        wn_ema_alpha=0.05,
        wn_freeze_frac=0.85,
        alpha_lr=0.05,
    )
    return [
        # 1. Plain RMSNorm + Muon (PR #323 hparams)
        dict(base, name="wn-muon-base", optimizer="muon", wn_where="none"),
        # 2. WhitenNorm on BOTH norms (learnable alpha init 0.5, p=0.5, WITH zero-jump basis compensation)
        dict(base, name="wn-muon-both-p05-comp", optimizer="muon", wn_where="both", wn_init_alpha=0.5, wn_power=0.5, wn_compensate=True),
        # 3. WhitenNorm on BOTH norms (learnable alpha init 0.5, p=0.25, WITH zero-jump basis compensation)
        dict(base, name="wn-muon-both-p025-comp", optimizer="muon", wn_where="both", wn_init_alpha=0.5, wn_power=0.25, wn_compensate=True),
        # 4. WhitenNorm on ATTENTION ONLY (norm1 — half compute, following the model's own learned preference!)
        dict(base, name="wn-muon-attn-p025-comp", optimizer="muon", wn_where="attn", wn_init_alpha=0.5, wn_power=0.25, wn_compensate=True),
        # 5. WhitenNorm on BOTH norms, NO compensation control (p=0.25, init 0.2)
        dict(base, name="wn-muon-both-p025-nocomp", optimizer="muon", wn_where="both", wn_init_alpha=0.2, wn_power=0.25, wn_compensate=False),
    ]


@app.local_entrypoint()
def main():
    cfgs = build_arms()
    out_dir = HERE / "runs" / "whitennorm"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Launching {len(cfgs)} WhitenNorm arms on 1xH100 each: {[c['name'] for c in cfgs]}", flush=True)
    results = list(run_wn_remote.map(cfgs))

    print("\n=== WHITENNORM SUMMARY ===")
    for res in results:
        p = out_dir / f"{res['name']}.json"
        p.write_text(json.dumps(res, indent=2))
        _log_trackio(res, p)
        s = res["summary"]
        fa = s.get("final_alphas") or {}
        parts = []
        if "alpha_attn_mean" in fa:
            parts.append(f"a_attn={fa['alpha_attn_mean']:.3f}")
        if "alpha_mlp_mean" in fa:
            parts.append(f"a_mlp={fa['alpha_mlp_mean']:.3f}")
        a_str = " ".join(parts)
        print(f"{res['name']:32s} final_val={s['final_val_loss']:.5f} time={s['total_train_time_s']:6.1f}s {a_str}")
