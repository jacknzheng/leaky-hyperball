"""Regenerate the archived validation comparison; requires matplotlib."""
from pathlib import Path
import csv
import gzip
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for row in json.loads((root / "run-index.json").read_text()):
    name = row["experiment"]
    if name.startswith("covariance-cadence-"):
        interval = row["refresh_every"]
        paths = [root / f"covariance-cadence/{stage}/covariance-{interval}/metrics.jsonl.gz"
                 for stage in ("pilot", "full")]
    elif name.startswith("covariance-ablation-"):
        paths = [root / f"covariance-ablation/results/{name.rsplit('-', 1)[1]}/metrics.jsonl.gz"]
    elif name == "full-muonh-plain":
        paths = []
    else:
        paths = [root / name / "results/metrics.jsonl.gz"]
    values = {}
    for path in paths:
        with gzip.open(path, "rt") as stream:
            for line in stream:
                record = json.loads(line)
                if record.get("event") == "validation":
                    values[record["step"]] = record["val_loss"]
    if name == "full-muonh-plain":
        with (root / name / "validation.csv").open() as stream:
            values = {int(record["step"]): float(record["validation_loss"])
                      for record in csv.DictReader(stream) if record["run"] == "Full MuonH"}
    steps = sorted(values)
    assert steps[-1] == row["step"]
    assert abs(values[steps[-1]] - row["validation_loss"]) < 1e-9
    label = name + (" (partial)" if row["status"] == "partial_record" else "")
    axis = axes[0 if name.startswith("weighted-muonh") else 1]
    axis.plot(steps, [values[step] for step in steps], label=label, linewidth=1.5)

for axis, title in zip(axes, ("Weighted covariance + MuonH", "Earlier covariance experiments")):
    axis.set(title=title, xlabel="Training update", ylabel="Validation loss (lower is better)")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=7)
fig.suptitle("Seed 0, shared update-975 checkpoint; learning rates differ between panels")
fig.tight_layout()
fig.savefig(root / "validation-overview.png", dpi=180)
plt.close(fig)
