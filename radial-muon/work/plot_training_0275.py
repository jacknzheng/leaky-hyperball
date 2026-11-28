from pathlib import Path
import os
os.environ.setdefault("MPLCONFIGDIR", str(Path("work/mpl-cache").resolve()))
import csv
import json
import re
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

root = Path("outputs/muon-radial")
data = {}
with (root / "seed-replication-0275.csv").open() as f:
    summary = {int(r["seed"]): r for r in csv.DictReader(f)}
for seed in range(7):
    path = root / "runs" / f"s{seed}-lr0.0275-adaptive"
    rows = [json.loads(line) for line in (path / "norms.jsonl").read_text().splitlines()]
    vals = [(int(t), float(v)) for t,v in re.findall(r"^step:(\d+)/3250 val_loss:([\d.]+)", (path / "console.log").read_text(), re.M)]
    assert vals[0][0] == 0 and vals[-1] == (3250,float(summary[seed]["validation_loss"]))
    assert all(len(r["matrices"]) == 72 for r in rows)
    assert all(r["step"] > p["step"] for p,r in zip(rows,rows[1:]))
    assert len(rows) == 132 and rows[-1]["step"] == 3250
    data[seed] = (rows,vals)
colors = ["#adb5bd"]*4 + ["#16699a","#c05417","#00856f"]
plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False, "axes.titlelocation":"left","axes.titleweight":"bold","axes.labelcolor":"#354651","text.color":"#213541","axes.edgecolor":"#b0b8bf","xtick.color":"#414c54","ytick.color":"#414c54"})
fig, ax = plt.subplots(3,2,figsize=(11,9))
fig.subplots_adjust(left=.092,right=.96,bottom=.075,top=.866,hspace=.65,wspace=.27)
fig.text(.092,.958,"Radial-corrected Muon at a peak learning rate of 0.0275",size=17,weight="bold")
fig.text(.092,.924,"Dashed line marks the first update with radial correction (step 976).",size=11)
legend=[Line2D([],[],color=colors[i],lw=2,label=s) for i,s in zip([0,4,5,6],["Seeds 0–3","Seed 4","Seed 5","Seed 6"])]
fig.legend(handles=legend,loc="upper right",bbox_to_anchor=(.968,.951),frameon=False,ncol=2,columnspacing=.85,handlelength=1.8)
for seed,(rows,vals) in data.items():
    steps=[r["step"] for r in rows]
    grad=[r["grad_norm"] for r in rows]
    kw=dict(color=colors[seed],alpha=.72 if seed<4 else .95,lw=1.1 if seed<4 else 1.55)
    ax[0,0].plot(steps,[r["weight_pre"] for r in rows],**kw)
    ax[0,1].plot(steps,[math.sqrt(sum(m["weight_pre"]**2 for m in r["matrices"].values())) for r in rows],**kw)
    ax[1,0].plot(steps,grad,**kw)
    ax[1,1].plot([t for t in steps if t>=2500],[g for t,g in zip(steps,grad) if t>=2500],**kw)
    ax[2,0].plot(*zip(*vals),**kw)
    ax[2,1].scatter(seed, vals[-1][1], color=colors[seed],s=45,zorder=3)
    ax[2,1].annotate(f"{vals[-1][1]:.5f}", (seed,vals[-1][1]), xytext=(0,8), textcoords="offset points", ha="center",fontsize=8)
titles=["All model weights","Weights updated by Muon","Whole-model gradient norm","Gradient norm over the last 750 steps","Validation loss","Final validation loss by seed"]
ylabs=["Weight norm","Weight norm","Gradient norm","Gradient norm","Loss (log scale)","Loss"]
for i,(a,ttl,ylabel) in enumerate(zip(ax.flat,titles,ylabs)):
    a.set_title(ttl,fontsize=12,pad=7)
    a.set_ylabel(ylabel)
    a.set_xlabel("Seed" if i==5 else "Training step")
    a.grid(axis="y",alpha=.20)
    if i in (0,1,2,4):
        a.axvline(976,lw=1,ls="--",color="#525e66",zorder=0)
        a.set_xlim(-30,3280)
        a.set_xticks([0,1000,2000,3250])
ax[0,0].yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f"{v/1000:g}k" if v else "0"))
ax[1,1].set_xlim(2490,3260)
ax[1,1].set_xticks([2500,2750,3000,3250])
ax[2,0].set_yscale("log")
ax[2,0].set_yticks([3.3,4,5,7,10],["3.3","4","5","7","10"])
ax[2,0].minorticks_off()
ax[2,1].set_xticks(range(7))
ax[2,1].ticklabel_format(axis="y",style="plain",useOffset=False)
ax[2,1].margins(x=.1,y=.22)
fig.savefig(root/"training-curves-0275.png",dpi=175,facecolor="white")
