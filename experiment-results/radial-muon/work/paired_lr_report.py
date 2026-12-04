from pathlib import Path
from statistics import mean, stdev
import ast
import csv
import json
import math
import re

root = Path('outputs/muon-radial')
rows = []
for seed in range(4):
    row = dict(seed=seed, steps=3250, cohort="sweep" if seed == 0 else "replication")
    configs = []
    for lr in ("0.025", "0.0275"):
        folder = root / "runs" / f"s{seed}-lr{lr}-adaptive"
        result = json.loads((folder / "result.json").read_text())
        log = (folder / "console.log").read_text()
        match = re.search(r"^config=(\{.*\}) start=(\d+) mode=adaptive stop=3250$", log, re.M)
        cfg = ast.literal_eval(match[1])
        assert cfg.pop("peak_lr") == float(lr) and cfg["seed"] == seed
        assert int(match[2]) == (975 if seed == 0 and lr == "0.025" else 0)
        assert cfg["switch"] == 975 and cfg["batch"] == 524288
        configs.append(cfg)
        loss = float(re.search(r"^step:3250/3250 val_loss:([\d.]+)", log, re.M)[1])
        assert loss == result["val_loss"] and result["checkpoint"]
        data = [json.loads(line) for line in (folder / "norms.jsonl").read_text().splitlines()]
        radial = [r for r in data if r["mode"] == "adaptive"]
        assert radial[0]["step"] == 976 and radial[-1]["step"] == 3250
        start = math.sqrt(sum(m["weight_pre"]**2 for m in radial[0]["matrices"].values()))
        end = math.sqrt(sum(m["weight_post"]**2 for m in radial[-1]["matrices"].values()))
        row[f"loss_{lr}"] = loss
        row[f"weight_change_pct_{lr}"] = 100 * (end / start - 1)
        row[f"final_raw_grad_{lr}"] = radial[-1]["grad_norm"]
        for hi in (2750, 3000, 3250):
            window = [r["grad_norm"] for r in radial if hi - 250 < r["step"] <= hi]
            assert len(window) == 10
            row[f"avg_grad_{hi-249}_{hi}_{lr}"] = mean(window)
        row[f"checkpoint_{lr}"] = result["checkpoint"]
    assert configs[0] == configs[1]
    row["loss_difference_0275_minus_025"] = round(row["loss_0.0275"] - row["loss_0.025"], 5)
    rows.append(row)
with (root / "paired-seeds-025-vs-0275.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
for r in rows:
    print(r["seed"],r["loss_0.025"],r["loss_0.0275"],r["loss_difference_0275_minus_025"],r["weight_change_pct_0.0275"])
for cohort in (rows[1:], rows):
    print("n",len(cohort), "losses",*[mean(r[f"loss_{lr}"] for r in cohort) for lr in ("0.025","0.0275")],
          "mean difference",mean(r["loss_difference_0275_minus_025"] for r in cohort))
