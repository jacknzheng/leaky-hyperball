import ast
import csv
import json
import math
import os
import re
from pathlib import Path
from statistics import mean

os.environ.setdefault("MPLCONFIGDIR", str(Path("work/mpl-cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("outputs/muon-radial")
rates = [0.0225, 0.02375, 0.025, 0.02625, 0.0275]
rows = []
configs = []
for rate in rates:
    folder = root / "runs" / f"s0-lr{rate}-adaptive"
    result = json.loads((folder / "result.json").read_text())
    log = (folder / "console.log").read_text()
    cfg_match = re.search(r"^config=(\{.*\}) start=(\d+) mode=adaptive stop=3250$", log, re.M)
    config = ast.literal_eval(cfg_match[1])
    assert config.pop("peak_lr") == rate and config["seed"] == 0 and config["switch"] == 975
    assert int(cfg_match[2]) == (975 if rate == 0.025 else 0)
    configs.append(config)
    loss = float(re.search(r"^step:3250/3250 val_loss:([\d.]+)", log, re.M)[1])
    assert result["val_loss"] == loss and result["checkpoint"]
    records = [json.loads(line) for line in (folder / "norms.jsonl").read_text().splitlines()]
    corrected = [r for r in records if r["mode"] == "adaptive"]
    assert corrected[0]["step"] == 976 and corrected[-1]["step"] == 3250
    start = math.sqrt(sum(m["weight_pre"] ** 2 for m in corrected[0]["matrices"].values()))
    end = math.sqrt(sum(m["weight_post"] ** 2 for m in corrected[-1]["matrices"].values()))
    row = dict(peak_lr=rate, seed=0, steps=3250, source="prior" if rate == 0.025 else "new",
               final_validation_loss=loss, muon_weight_at_switch=start, muon_weight_at_end=end,
               muon_weight_change_pct=(end / start - 1) * 100, final_raw_gradient_norm=corrected[-1]["grad_norm"])
    for hi in (2750, 3000, 3250):
        gradients = [r["grad_norm"] for r in corrected if hi-250 < r["step"] <= hi]
        assert len(gradients) == 10
        row[f"avg_gradient_steps_{hi-249}_{hi}"] = mean(gradients)
    row["checkpoint"] = result["checkpoint"]
    rows.append(row)
assert all(c == configs[0] for c in configs)
for row in rows:
    row["loss_minus_center"] = round(row["final_validation_loss"] - rows[2]["final_validation_loss"], 5)
with (root / "fine-sweep-seed0.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
for r in rows:
    print(r["peak_lr"], r["final_validation_loss"], r["loss_minus_center"], round(r["muon_weight_change_pct"], 5),
          round(r["final_raw_gradient_norm"], 5))
with (root / "sweep-results.csv").open() as f:
    prior = list(csv.DictReader(f))
fig, (wide, detail) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
wide.scatter([float(r["peak_lr"]) for r in prior], [float(r["validation_loss"]) for r in prior],
             color="#435265", label="Prior sweep", s=36)
new = [r for r in rows if r["source"] == "new"]
wide.scatter([r["peak_lr"] for r in new], [r["final_validation_loss"] for r in new],
             color="#157969", label="New runs", s=36)
wide.axvspan(min(rates), max(rates), color="#157969", alpha=.08)
wide.set(xlabel="Peak learning rate", ylabel="Final validation loss", title="All nine rates")
wide.legend(frameon=False)
detail.axhline(0, color="#435265", lw=1, linestyle="--")
detail.scatter(rates, [r["loss_minus_center"] for r in rows],
               c=["#435265" if r["source"] == "prior" else "#157969" for r in rows], s=45)
detail.set_xticks(rates, [f"{r:g}" for r in rates])
detail.set(xlabel="Peak learning rate", ylabel="Final loss minus loss at 0.025", title="Within 10% of 0.025")
detail.ticklabel_format(axis="y", style="plain", useOffset=False)
for ax in (wide, detail):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
fig.suptitle("Radial-corrected Muon · seed 0 · 3,250 steps")
fig.savefig(root / "fine-sweep-seed0.png", dpi=170)
