import ast
import csv
import json
import math
import re
from pathlib import Path
from statistics import mean, stdev

root = Path("outputs/muon-radial")
results = []
reference = None
for seed in range(7):
    folder = root / "runs" / f"s{seed}-lr0.0275-adaptive"
    checkpoint = json.loads((folder / "result.json").read_text())
    console = (folder / "console.log").read_text()
    config = ast.literal_eval(re.search(r"^config=(\{.*\}) start=0 mode=adaptive stop=3250$", console, re.M)[1])
    assert config.pop("seed") == seed and config["peak_lr"] == 0.0275 and config["switch"] == 975
    if reference is None:
        reference = config
    assert config == reference
    validation = re.search(r"^step:3250/3250 val_loss:([\d.]+)", console, re.M)
    loss = float(validation[1])
    assert checkpoint["val_loss"] == loss and checkpoint["checkpoint"]
    records = [json.loads(line) for line in (folder / "norms.jsonl").read_text().splitlines()]
    corrected = [r for r in records if r["mode"] == "adaptive"]
    assert corrected[0]["step"] == 976 and corrected[-1]["step"] == 3250
    assert len({r["step"] for r in corrected}) == len(corrected)
    start = math.sqrt(sum(m["weight_pre"] ** 2 for m in corrected[0]["matrices"].values()))
    end = math.sqrt(sum(m["weight_post"] ** 2 for m in corrected[-1]["matrices"].values()))
    row = dict(seed=seed, peak_lr=0.0275, steps=3250, validation_loss=loss,
               muon_weight_at_switch=start, muon_weight_at_end=end,
               weight_change_percent=100 * (end / start - 1),
               final_gradient_norm=corrected[-1]["grad_norm"])
    for hi in (2750, 3000, 3250):
        window = [r["grad_norm"] for r in corrected if hi - 250 < r["step"] <= hi]
        assert len(window) == 10
        row[f"mean_gradient_steps_{hi-249}_{hi}"] = mean(window)
    row["checkpoint"] = checkpoint["checkpoint"]
    results.append(row)

dest = root / "seed-replication-0275.csv"
with dest.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
for row in results:
    print(row)
for subset in (results[4:], results[1:4], results[1:], results):
    losses = [r["validation_loss"] for r in subset]
    print("n", len(losses), "mean loss", mean(losses), "sample SD", stdev(losses), "mean minus seed 0", mean(losses) - results[0]["validation_loss"])
