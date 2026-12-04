"""Build the all-run measurement tables and seed-0 angular-change plot.

Run from radial-muon/. Norms and angles come from the saved per-matrix logs.
"""
import csv
import gzip
import io
import json
import math
import re
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("outputs/muon-radial")
step_rows, loss_rows, summaries = [], [], []
matrix_fields = [
    "run", "step", "matrix", "weight_pre", "weight_post", "grad_norm", "q_norm",
    "w_dot_q", "alignment", "decay", "angle_radians", "update_norm",
    "update_norm_source", "log_radius_gradient", "target_radius",
]
with (root / "matrix-metrics.csv.gz").open("wb") as raw, gzip.GzipFile(
    filename="", fileobj=raw, mode="wb", mtime=0
) as packed, io.TextIOWrapper(packed, encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=matrix_fields)
    writer.writeheader()
    for f in sorted((root / "runs").glob("*/norms.jsonl")):
        name = f.parent.name
        console = (f.parent / "console.log").read_text()
        losses = re.findall(r"^step:(\d+)/3250 val_loss:([\d.]+)", console, re.M)
        for step, value in losses:
            loss_rows.append(dict(run=name, step=int(step), validation_loss=float(value)))
        final = json.loads((f.parent / "result.json").read_text())["val_loss"]
        assert losses[-1][0] == "3250" and float(losses[-1][1]) == final
        seed, rate, variant = name.split("-", 2)
        summaries.append(dict(run=name, seed=int(seed[1:]), peak_lr=float(rate[2:]),
                              variant=variant, final_step=3250, final_validation_loss=final))
        for line in f.read_text().splitlines():
            record = json.loads(line)
            matrices = record["matrices"]
            assert len(matrices) == 72
            distances, angles = [], []
            for key, matrix in matrices.items():
                a, b, angle = (matrix[k] for k in ("weight_pre", "weight_post", "angle_radians"))
                if angle is not None:
                    angles.append(angle)
                if "update_norm" in matrix:
                    distance, source = matrix["update_norm"], "measured"
                else:
                    # Stable chord length, including a zero starting or ending norm.
                    assert angle is not None or a*b == 0
                    distance = math.hypot(b-a, 2*math.sqrt(a*b)*math.sin((angle or 0)/2))
                    source = "reconstructed"
                distances.append(distance)
                writer.writerow(dict(matrix, matrix=key, run=name, step=record["step"],
                                     update_norm=distance, update_norm_source=source))
            before = math.hypot(*(m["weight_pre"] for m in matrices.values()))
            change = math.hypot(*distances)
            step_rows.append(dict(run=name, step=record["step"], mode=record["mode"],
                                  lr=record["lr"], weight_before=before,
                                  weight_after=math.hypot(*(m["weight_post"] for m in matrices.values())),
                                  update_norm=change, update_to_weight=change/before if before else None,
                                  grad_norm=math.hypot(*(m["grad_norm"] for m in matrices.values())),
                                  median_matrix_angle_rad=median(angles) if angles else None,
                                  matrices_with_defined_angle=len(angles)))

for filename, rows in [("all-run-metrics.csv", step_rows), ("all-validation-loss.csv", loss_rows),
                       ("all-run-results.csv", summaries)]:
    with (root / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

fig, ax = plt.subplots(figsize=(8.8, 4.7), layout="constrained")
for variant, label, color, style in [
    ("hyperradius-runpod", "Learned radius", "#007680", "-"),
    ("adaptive", "MuonC", "#853d93", "--"),
    ("postnorm", "Fixed radius", "#ab5227", ":"),
]:
    selected = [r for r in step_rows if r["run"] == f"s0-lr0.0275-{variant}" and r["step"] >= 976]
    ax.plot([r["step"] for r in selected], [math.degrees(r["median_matrix_angle_rad"]) for r in selected],
            style, color=color, label=label, linewidth=2)
ax.set(xlabel="Training update", ylabel="Median matrix rotation (degrees)")
ax.set_title("One-step rotation during cooldown · seed 0 · peak LR 0.0275", loc="left")
ax.grid(axis="y", alpha=0.2)
ax.legend(frameon=False)
fig.savefig(root / "angular-change-seed0.png", dpi=160)
