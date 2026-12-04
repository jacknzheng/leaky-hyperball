"""Create canonical Qualia tables and seed historical baseline curves from workspace artifacts."""

import asyncio
import csv
import json
from pathlib import Path
import qualia

ROOT = Path(__file__).resolve().parents[2]  # repo root


async def main():
    val_cols = [
        {"name": "run_id", "type": "str", "nullable": False},
        {"name": "method", "type": "str", "nullable": False},
        {"name": "gamma", "type": "float", "nullable": True},
        {"name": "exponent", "type": "float", "nullable": True},
        {"name": "refresh_every", "type": "int", "nullable": True},
        {"name": "step", "type": "int", "nullable": False},
        {"name": "val_loss", "type": "float", "nullable": False},
        {"name": "val_minus_clip15", "type": "float", "nullable": True},
        {"name": "val_minus_vanilla_muonh", "type": "float", "nullable": True},
        {"name": "train_seconds", "type": "float", "nullable": True},
        {"name": "step_ms", "type": "float", "nullable": True},
    ]
    diag_cols = [
        {"name": "run_id", "type": "str", "nullable": False},
        {"name": "step", "type": "int", "nullable": False},
        {"name": "train_loss", "type": "float", "nullable": False},
        {"name": "lr", "type": "float", "nullable": False},
        {"name": "step_ms", "type": "float", "nullable": False},
        {"name": "median_proposal_norm", "type": "float", "nullable": False},
        {"name": "median_delta_norm", "type": "float", "nullable": False},
        {"name": "median_min_gain", "type": "float", "nullable": False},
        {"name": "median_max_gain", "type": "float", "nullable": False},
        {"name": "median_gain_ratio", "type": "float", "nullable": False},
        {"name": "median_max_rel_var", "type": "float", "nullable": False},
        {"name": "median_med_pc_shift", "type": "float", "nullable": False},
        {"name": "median_top_pc_shift", "type": "float", "nullable": False},
    ]
    summary_cols = [
        {"name": "run_id", "type": "str", "nullable": False},
        {"name": "method", "type": "str", "nullable": False},
        {"name": "gamma", "type": "float", "nullable": True},
        {"name": "exponent", "type": "float", "nullable": True},
        {"name": "refresh_every", "type": "int", "nullable": True},
        {"name": "steps", "type": "int", "nullable": False},
        {"name": "final_val_loss", "type": "float", "nullable": False},
        {"name": "delta_vs_clip15", "type": "float", "nullable": True},
        {"name": "delta_vs_vanilla_muonh", "type": "float", "nullable": True},
        {"name": "train_seconds", "type": "float", "nullable": True},
        {"name": "stop_reason", "type": "str", "nullable": False},
        {"name": "world_size", "type": "int", "nullable": True},
    ]

    val_tbl = await qualia.Table.create(
        title="Validation loss curves by preconditioner",
        columns=val_cols,
    )
    diag_tbl = await qualia.Table.create(
        title="Training and preconditioner diagnostics",
        columns=diag_cols,
    )
    summary_tbl = await qualia.Table.create(
        title="Final validation loss by preconditioner",
        columns=summary_cols,
    )

    # Read historical baselines from workspace files
    clip15 = {}
    clip5 = {}
    tuned_muon = {}
    vanilla_muonh = {}

    with (ROOT / "experiment-results/spike-capped-muonh/normalized-input-refresh-ablation/validation-comparison.csv").open() as f:
        for row in csv.DictReader(f):
            s = int(row["update"])
            clip5[s] = float(row["refresh5"])
            clip15[s] = float(row["refresh15"])

    for k, v in json.loads(
        (ROOT / "experiment-results/spike-capped-muonh/normalized-input-refresh-ablation/tuned-muon-seed0.json").read_text()
    ).items():
        tuned_muon[int(k)] = float(v)

    with (ROOT / "experiment-results/spike-capped-muonh/vanilla-tuned-seed0/validation.jsonl").open() as f:
        for line in f:
            rec = json.loads(line)
            vanilla_muonh[int(rec["step"])] = float(rec["val_loss"])

    baselines = [
        ("spike_capped_r15", "spike_capped", None, -0.5, 15, clip15, 1167.4, 4),
        ("spike_capped_r5", "spike_capped", None, -0.5, 5, clip5, 1427.1, 4),
        ("vanilla_muonh_s0", "vanilla_muonh", None, None, None, vanilla_muonh, None, 4),
        ("tuned_muon_s0", "tuned_muon", None, None, None, tuned_muon, None, 4),
    ]

    val_rows, val_ids = [], []
    sum_rows, sum_ids = [], []
    for run_id, method, gamma, exp, ref, curve, tsec, ws in baselines:
        for step in sorted(curve):
            v = curve[step]
            val_rows.append(dict(
                run_id=run_id,
                method=method,
                gamma=gamma,
                exponent=exp,
                refresh_every=ref,
                step=step,
                val_loss=v,
                val_minus_clip15=v - clip15[step] if step in clip15 else None,
                val_minus_vanilla_muonh=v - vanilla_muonh[step] if step in vanilla_muonh else None,
                train_seconds=None,
                step_ms=None,
            ))
            val_ids.append(f"{run_id}:step-{step}")
        final_step = max(curve)
        final_v = curve[final_step]
        sum_rows.append(dict(
            run_id=run_id,
            method=method,
            gamma=gamma,
            exponent=exp,
            refresh_every=ref,
            steps=final_step,
            final_val_loss=final_v,
            delta_vs_clip15=final_v - clip15[final_step],
            delta_vs_vanilla_muonh=final_v - vanilla_muonh[final_step],
            train_seconds=tsec,
            stop_reason="completed",
            world_size=ws,
        ))
        sum_ids.append(run_id)

    r_val = await val_tbl.write(val_rows, row_ids=val_ids)
    await val_tbl.flush()
    r_sum = await summary_tbl.write(sum_rows, row_ids=sum_ids)
    await summary_tbl.flush()

    table_ids = {
        "val_table_id": val_tbl.table_id,
        "diag_table_id": diag_tbl.table_id,
        "summary_table_id": summary_tbl.table_id,
    }
    (ROOT / "experiment-results" / "tikhonov-muonh" / "table_ids.json").write_text(json.dumps(table_ids, indent=2))
    print(json.dumps({"val_receipt": r_val, "summary_receipt": r_sum, "table_ids": table_ids}, indent=2, default=str))


if __name__ == "__main__":
    asyncio.run(main())
