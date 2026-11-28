from pathlib import Path
from statistics import median
import csv
import json
import math
import os
import re

base = Path(__file__).resolve().parents[2] / "outputs/muon-radial"
runs = base / "runs"

def read_validation(folder):
    entries = re.findall(r"^step:(\d+)/3250 val_loss:([\d.]+)", (folder / "console.log").read_text(), re.M)
    return {int(step): float(loss) for step, loss in entries}

fields = ("weight_pre", "weight_post", "update_norm", "q_norm", "grad_norm")
all_rows = []
final = []
snapshots = {}
for seed in (0, 1):
    for arm, suffix in (("fixed", "postnorm" if seed == 0 else "postnorm-runpod"), ("learned", "hyperradius-runpod")):
        folder = runs / f"s{seed}-lr0.0275-{suffix}"
        snapshots[seed, arm] = rows = {}
        for line in (folder / "norms.jsonl").read_text().splitlines():
            row = json.loads(line)
            assert row["step"] not in rows
            rows[row["step"]] = row
        losses = read_validation(folder)
        assert 975 in losses and 3250 in losses
        if seed == 1:
            assert set(rows) == {976, 977, *range(1000, 3251, 25)} and all(r["train_loss"] > 0 for r in rows.values())
        for step in sorted(rows.keys() | losses.keys()):
            summary = dict(seed=seed, arm=arm, step=step, val_loss=losses.get(step))
            if step in rows:
                r = rows[step]
                matrices = list(r["matrices"].values())
                assert len(matrices) == 72
                for field in fields:
                    summary[field] = math.hypot(*(m[field] for m in matrices))
                angles = [m["angle_radians"] for m in matrices]
                assert all(a is not None for a in angles)
                summary.update(lr=r["lr"], total_model_gradient_norm=r["grad_norm"], total_model_weight_pre=r["weight_pre"],
                               train_batch_loss=r.get("train_loss"), update_over_weight=summary["update_norm"] / summary["weight_pre"],
                               median_angle_deg=math.degrees(median(angles)),
                               tangential_update_norm=math.hypot(*(m["weight_post"]*math.sin(m["angle_radians"]) for m in matrices)),
                               weight_change_pct=100*(summary["weight_post"]/math.hypot(*(m["weight_pre"] for m in rows[976]["matrices"].values()))-1))
                if seed == 1:
                    assert median(angles) == r["median_angle_radians"]
                    assert r["muon_update_to_weight"] == summary["update_over_weight"]
                if step == 3250:
                    final.append(summary)
            all_rows.append(summary)

for seed in (0, 1):
    a, b = (snapshots[seed, arm][976] for arm in ("fixed", "learned"))
    assert set(a["matrices"]) == set(b["matrices"])
    keys = fields + ("w_dot_q", "alignment", "angle_radians")
    assert all(a["matrices"][n][k] == b["matrices"][n][k] for n in a["matrices"] for k in keys)
    if seed == 1:
        for step in (976,977):
            assert snapshots[seed,"fixed"][step]["train_loss"] == snapshots[seed,"learned"][step]["train_loss"]
    initial_val = [r["val_loss"] for r in all_rows if r["seed"]==seed and r["step"]==975]
    assert len(initial_val) == 2 and initial_val[0] == initial_val[1]

def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)

write_csv(base/"radius-replication-metrics.csv", all_rows)
block_rows = []
for (seed,arm), rows in snapshots.items():
    for step in sorted(rows):
        for block in range(12):
            names = [n for n in rows[step]["matrices"] if n.startswith(f"blocks.{block}.")]
            assert len(names) == 6
            w = math.hypot(*(rows[step]["matrices"][n]["weight_post"] for n in names))
            start = math.hypot(*(rows[976]["matrices"][n]["weight_pre"] for n in names))
            block_rows.append(dict(seed=seed,arm=arm,step=step,transformer_block=block,weight_norm=w,change_pct=100*(w/start-1)))
write_csv(base/"radius-replication-blocks.csv", block_rows)
control = {s:read_validation(runs/f"s{s}-lr0.0275-adaptive")[3250] for s in (0,1)}
print(json.dumps(dict(final=final, archived_muonC_final=control,
                      step975_val=[r for r in all_rows if r["step"]==975],
                      learned_block_change_seed1=[round(r["change_pct"],2) for r in block_rows if (r["seed"],r["arm"],r["step"])==(1,"learned",3250)]),indent=2))

os.environ.setdefault("MPLCONFIGDIR", str(base.parents[1]/"work/mpl-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
fig, axes = plt.subplots(2,3,figsize=(13,7.4))
fig.subplots_adjust(left=.072,right=.985,bottom=.09,top=.81,wspace=.31,hspace=.48)
panels = [("val_loss","Validation loss"),("train_batch_loss","Training batch loss"),("weight_post","Weight norm"),
          ("update_norm","Weight update norm"),("update_over_weight","Update / starting weight norm"),("median_angle_deg","Median angle per matrix (degrees)")]
for ax,(key,title) in zip(axes.flat,panels):
    for arm,color,ls in (("learned","#00776d","-"),("fixed","#a84b2d","--")):
        data=[r for r in all_rows if r["seed"]==1 and r["arm"]==arm and r.get(key) is not None]
        ax.plot([r["step"] for r in data],[r[key] for r in data],color=color,lw=1.8,ls=ls,label="Learned radius" if arm=="learned" else "Fixed radius")
    ax.set_title(title,loc="left",fontsize=12,weight="bold")
    ax.set_xlim(940,3280)
    ax.set_xticks([1000,1750,2500,3250])
    ax.grid(axis="y",alpha=.22)
    ax.spines[["top","right"]].set_visible(False)
    if key in ("update_norm","update_over_weight","median_angle_deg"):
        ax.set_yscale("log")
        ax.set_xlabel("Training update")
    if key=="update_over_weight":
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{100*x:g}%"))
    if key=="median_angle_deg":
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:g}°"))
fig.text(.072,.947,"Learning the radius on seed 1",weight="bold",fontsize=21)
fig.text(.072,.901,"Both runs resumed at update 975  ·  peak Muon LR 0.0275  ·  72 hidden matrices",fontsize=11)
handles,labels=axes.flat[0].get_legend_handles_labels()
fig.legend(handles,labels,loc="upper right",bbox_to_anchor=(.98,.974),frameon=False,ncol=2)
fig.savefig(base/"radius-replication-seed1.png",dpi=160)

fig, ax = plt.subplots(figsize=(8.2,4.3),layout="constrained")
for seed,color,marker in ((0,"#737990","s"),(1,"#00776d","o")):
    end = [r for r in block_rows if (r["seed"],r["arm"],r["step"])==(seed,"learned",3250)]
    ax.plot([r["transformer_block"]+1 for r in end],[r["change_pct"] for r in end],marker=marker,ms=5,
            label=f"Seed {seed}",color=color,lw=1.7)
ax.axhline(0,color="#3b4852",lw=.8)
ax.set(xticks=range(1,13),xlabel="Transformer block (input to output)",ylabel="Change in weight norm (%)")
ax.set_title("Learned radius from update 975 to 3250",loc="left",weight="bold")
ax.spines[["top","right"]].set_visible(False)
ax.grid(axis="y",alpha=.2)
ax.legend(frameon=False)
fig.savefig(base/"radius-replication-blocks.png",dpi=160)
