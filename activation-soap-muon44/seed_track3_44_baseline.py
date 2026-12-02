"""Create Qualia live tables for Activation-SOAP-Muon (#44) and seed the Track 3 #44 reference curve."""

import asyncio
import json
from pathlib import Path
import qualia

ROOT = Path(__file__).resolve().parent


def parse_ref_log(path: Path):
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith("step:") and "val_loss:" in line:
            parts = line.split()
            step = int(parts[0].split(":")[1].split("/")[0])
            val = float(parts[1].split(":")[1])
            tsec = float(parts[2].split(":")[1].rstrip("s"))
            step_ms = float(parts[3].split(":")[1].rstrip("ms"))
            rows.append((step, val, tsec, step_ms))
    return rows


async def main():
    val_cols = [
        {"name": "run_id", "type": "str", "nullable": False},
        {"name": "mode", "type": "str", "nullable": False},
        {"name": "v_gamma", "type": "float", "nullable": True},
        {"name": "cov_gamma", "type": "float", "nullable": True},
        {"name": "step", "type": "int", "nullable": False},
        {"name": "val_loss", "type": "float", "nullable": False},
        {"name": "val_minus_ref44", "type": "float", "nullable": True},
        {"name": "train_seconds", "type": "float", "nullable": True},
        {"name": "step_ms", "type": "float", "nullable": True},
    ]
    diag_cols = [
        {"name": "run_id", "type": "str", "nullable": False},
        {"name": "step", "type": "int", "nullable": False},
        {"name": "train_loss", "type": "float", "nullable": False},
        {"name": "lr", "type": "float", "nullable": False},
        {"name": "mu", "type": "float", "nullable": False},
        {"name": "step_ms", "type": "float", "nullable": False},
        {"name": "median_trust_gate", "type": "float", "nullable": True},
        {"name": "median_soap_cosine", "type": "float", "nullable": True},
    ]
    summary_cols = [
        {"name": "run_id", "type": "str", "nullable": False},
        {"name": "mode", "type": "str", "nullable": False},
        {"name": "v_gamma", "type": "float", "nullable": True},
        {"name": "cov_gamma", "type": "float", "nullable": True},
        {"name": "steps", "type": "int", "nullable": False},
        {"name": "final_val_loss", "type": "float", "nullable": False},
        {"name": "first_step_le_328", "type": "int", "nullable": True},
        {"name": "delta_vs_ref44", "type": "float", "nullable": True},
        {"name": "train_seconds", "type": "float", "nullable": True},
        {"name": "stop_reason", "type": "str", "nullable": False},
        {"name": "world_size", "type": "int", "nullable": True},
    ]

    val_tbl = await qualia.Table.create(
        title="Validation loss curves (Track 3 #44 vs Activation-SOAP)",
        columns=val_cols,
    )
    diag_tbl = await qualia.Table.create(
        title="Training diagnostics (Activation-SOAP-Muon)",
        columns=diag_cols,
    )
    summary_tbl = await qualia.Table.create(
        title="Final validation summary (Track 3 #44 vs Activation-SOAP)",
        columns=summary_cols,
    )

    ref_rows = parse_ref_log(ROOT / "ref_track3_44.txt")
    assert len(ref_rows) > 0, "Failed to parse ref_track3_44.txt"

    val_records, val_ids = [], []
    first_le_328 = None
    for step, val, tsec, step_ms in ref_rows:
        if val <= 3.28 and first_le_328 is None:
            first_le_328 = step
        val_records.append(dict(
            run_id="track3_44_ref",
            mode="grad_soap_ref",
            v_gamma=0.0,
            cov_gamma=0.0,
            step=step,
            val_loss=val,
            val_minus_ref44=0.0,
            train_seconds=tsec,
            step_ms=step_ms,
        ))
        val_ids.append(f"track3_44_ref:step-{step}")

    last_step, last_val, last_tsec, _ = ref_rows[-1]
    sum_record = dict(
        run_id="track3_44_ref",
        mode="grad_soap_ref",
        v_gamma=0.0,
        cov_gamma=0.0,
        steps=last_step,
        final_val_loss=last_val,
        first_step_le_328=first_le_328,
        delta_vs_ref44=0.0,
        train_seconds=last_tsec,
        stop_reason="completed",
        world_size=8,
    )

    r_val = await val_tbl.write(val_records, row_ids=val_ids)
    await val_tbl.flush()
    r_sum = await summary_tbl.write([sum_record], row_ids=["track3_44_ref"])
    await summary_tbl.flush()

    out = {
        "val_table_id": val_tbl.table_id,
        "diag_table_id": diag_tbl.table_id,
        "summary_table_id": summary_tbl.table_id,
        "val_claim_id": r_val.get("claim_id") or val_tbl.table_id,
        "summary_claim_id": r_sum.get("claim_id") or summary_tbl.table_id,
        "ref_points": len(ref_rows),
        "ref_first_le_328": first_le_328,
        "ref_final_val": last_val,
    }
    (ROOT / "table_ids.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    asyncio.run(main())
