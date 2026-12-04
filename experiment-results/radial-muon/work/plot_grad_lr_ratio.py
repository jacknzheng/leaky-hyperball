import csv
import json
import math
import os
from pathlib import Path
import statistics as stats

os.environ.setdefault("MPLCONFIGDIR", str(Path("work/mpl-cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator

root = Path("outputs/muon-radial")
by_step = {}
samples = []
expected_steps = None
for seed in range(7):
    path = root / "runs" / f"s{seed}-lr0.0275-adaptive" / "norms.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    steps = [r["step"] for r in records]
    if expected_steps is None:
        expected_steps = steps
    assert steps == expected_steps and len(set(steps)) == 132 and steps[-1] == 3250
    for r in records:
        mats = r["matrices"].values()
        mg = math.hypot(*(m["grad_norm"] for m in mats))
        mw = math.hypot(*(m["weight_pre"] for m in mats))
        row = dict(seed=seed, step=r["step"], muon_lr=r["lr"],
                   grad_norm=r["grad_norm"], weight_norm=r["weight_pre"],
                   grad_over_weight=r["grad_norm"]/r["weight_pre"],
                   muon_grad_norm=mg, muon_weight_norm=mw, muon_grad_over_weight=mg/mw)
        samples.append(row)
        by_step.setdefault(r["step"], []).append(row)
with (root/"gradient-lr-ratios-0275.csv").open("w",newline="") as f:
    w = csv.DictWriter(f, fieldnames=samples[0])
    w.writeheader()
    w.writerows(samples)

steps = list(by_step)
lr = []
for t in steps:
    rates = {r["muon_lr"] for r in by_step[t]}
    assert len(rates) == 1 and len(by_step[t]) == 7
    lr.append(rates.pop())

blue, orange, grey = "#175e82", "#b54d19", "#424d55"
plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.edgecolor":"#adbac2","axes.titlelocation":"left","axes.titleweight":"bold",
                     "axes.labelcolor":grey,"text.color":"#1a3442","xtick.color":grey,"ytick.color":grey})
fig,axes = plt.subplots(2,2,figsize=(11,7))
fig.subplots_adjust(left=.085,right=.905,top=.79,bottom=.105,wspace=.58,hspace=.53)
fig.text(.085,.95,"Gradient norm, learning rate, and weight scale",fontsize=18,weight="bold")
fig.text(.085,.902,"Radial-corrected Muon   ·   peak LR 0.0275   ·   seeds 0–6",fontsize=12)
fig.legend(handles=[Line2D([],[],color=blue,lw=2.0,label="Mean across seeds"),
                    Patch(color=blue,alpha=.16,label="Seed range (min–max)"),
                    Line2D([],[],color=orange,lw=2,ls="--",label="Muon learning rate")],
           loc="upper left",bbox_to_anchor=(.08,.875),ncol=3,frameon=False,
           columnspacing=2,handlelength=2.4)
def trace(ax, key, ts):
    data = [[r[key] for r in by_step[t]] for t in ts]
    ax.fill_between(ts,[min(v) for v in data],[max(v) for v in data],color=blue,alpha=.16,lw=0)
    ax.plot(ts,[stats.mean(v) for v in data],lw=1.8,color=blue)
for ax,title in zip(axes[0],["Whole-model gradient · full run","Whole-model gradient · cooldown"]):
    zoom = ax is axes[0,1]
    ts = [t for t in steps if t>=976] if zoom else steps
    trace(ax,"grad_norm",ts)
    rhs = ax.twinx()
    rhs.plot(ts,[by_step[t][0]["muon_lr"] for t in ts],ls="--",lw=1.8,color=orange)
    rhs.set(ylabel="Muon learning rate",ylim=(0,.030))
    rhs.set_yticks([0,.01,.02,.0275],["0","0.01","0.02","0.0275"])
    rhs.spines["right"].set_visible(True)
    rhs.tick_params(axis="y",colors=orange)
    rhs.yaxis.label.set_color(orange)
    ax.set(ylabel="Raw gradient norm",title=title,ylim=(.04,.15) if zoom else (0,.51))
    if zoom:
        ax.set(xlim=(970,3265),xticks=[976,1750,2500,3250])
for ax,key,title in zip(axes[1],["grad_over_weight","muon_grad_over_weight"],
                        ["Gradient / weight · whole model","Gradient / weight · Muon matrices"]):
    ts = steps if key=="grad_over_weight" else steps[1:]
    if key=="muon_grad_over_weight":
        assert all(r[key]==0 for r in by_step[1])
    trace(ax,key,ts)
    ax.set(yscale="log",ylabel="‖gradient‖ / ‖weight‖",title=title)
    ax.yaxis.set_major_locator(LogLocator(base=10,subs=(1,)))
    if key=="muon_grad_over_weight":
        ax.set_yticks([.0001,.0003,.001])
        ax.set_yticklabels(["0.0001","0.0003","0.001"])
    else:
        ax.set_yticks([1e-6,1e-5,1e-4])
        ax.set_ylim(5e-7,1.1e-4)
    ax.minorticks_off()
for ax in axes.flat:
    ax.set_xlabel("Training step")
    ax.grid(axis="y",alpha=.2)
    if ax is not axes[0,1]:
        ax.set(xlim=(0,3270),xticks=[0,976,2000,3250])
        ax.axvline(976,lw=.9,ls=":",color=grey)
fig.text(.085,.018,"Dotted line: radial correction begins at step 976.  Ratio panels use log scales; the Muon ratio is zero at step 1 and is plotted from step 25.",fontsize=9)
fig.savefig(root/"gradient-lr-ratios-0275.png",dpi=170)
for t in [976,3050,3250]:
    print(t,{k:stats.mean(r[k] for r in by_step[t]) for k in ["muon_lr","grad_norm","grad_over_weight","muon_grad_over_weight"]})
