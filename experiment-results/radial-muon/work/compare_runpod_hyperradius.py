import csv
import json
import math
import re
from pathlib import Path
from statistics import median

root = Path("outputs/muon-radial")
runs = root / "runs"
folders = {"fixed": runs / "s0-lr0.0275-postnorm", "learned": runs / "s0-lr0.0275-hyperradius-runpod"}
def read_run(folder):
    logs = {r["step"]: r for line in (folder/"norms.jsonl").read_text().splitlines() if (r := json.loads(line))}
    losses = dict((int(t), float(v)) for t, v in re.findall(r"^step:(\d+)/3250 val_loss:([\d.]+)", (folder/"console.log").read_text(), re.M))
    assert 975 in losses and 3250 in losses and {976,3250} <= logs.keys()
    return logs, losses

fixed, fixed_loss = read_run(folders["fixed"])
learned, learned_loss = read_run(folders["learned"])
baseline_weights = fixed[976]["matrices"]
assert set(baseline_weights) == set(learned[976]["matrices"]) and len(baseline_weights) == 72
print("Restored step 975 validation:", fixed_loss[975], learned_loss[975])
for key in ("weight_pre","weight_post","grad_norm","q_norm","angle_radians","update_norm"):
    differences = [abs(learned[976]["matrices"][n][key]-m[key]) for n,m in baseline_weights.items()]
    print("Step 976", key, "largest absolute difference", max(differences))
rows=[]
for step in sorted(fixed.keys() | learned.keys()):
    row={"step":step}
    for label, logs, losses in (("fixed",fixed,fixed_loss),("learned",learned,learned_loss)):
        if step not in logs: continue
        mats=logs[step]["matrices"]
        before,after,delta=(math.hypot(*(m[field] for m in mats.values())) for field in ("weight_pre","weight_post","update_norm"))
        row.update({label+"_weight_before":before, label+"_weight_after":after, label+"_update_norm":delta, label+"_update_to_weight":delta/before, label+"_val_loss":losses.get(step,"")})
    rows.append(row)
with (root/"learned-vs-fixed-radius-seed0.csv").open("w", newline="") as f:
    wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(key for r in rows for key in r)))
    wr.writeheader()
    wr.writerows(rows)
print("Final:", rows[-1])
changes=[100*(m["weight_post"]/learned[976]["matrices"][name]["weight_pre"]-1) for name,m in learned[3250]["matrices"].items()]
print("Matrix radius changes min/median/max (%):", min(changes),median(changes),max(changes))

import os
os.environ.setdefault("MPLCONFIGDIR", str(Path("work/mpl-cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
fig,axes=plt.subplots(2,2,figsize=(10,6.5),layout='constrained')
for label,color,legend in [('learned','#006d77','Learned radius'),('fixed','#a84a24','Fixed radius')]:
    for ax,field in zip(axes.flat,['val_loss','weight_after','update_norm','update_to_weight']):
        pts=[(r['step'],float(r[label+'_'+field])) for r in rows if r.get(label+'_'+field,'')!='']
        t,v=zip(*pts)
        ax.plot(t,v,lw=1.8,color=color,ls=('-' if label=='learned' else '--'),label=legend)
for ax,title in zip(axes.flat,['Validation loss','Weight norm after update','Actual update norm','Update / starting weight norm']):
    ax.set_title(title,loc='left',weight='bold')
    ax.set_xlabel('Training update')
    ax.grid(axis='y',alpha=.2)
    ax.spines[['top','right']].set_visible(False)
axes[1,1].yaxis.set_major_formatter(PercentFormatter(1))
axes[0,0].legend(frameon=False)
fig.suptitle('Learning the radius of 72 Muon matrices  ·  seed 0  ·  peak LR 0.0275',fontsize=14,weight='bold')
fig.savefig(root/'learned-vs-fixed-radius-seed0.png',dpi=165)
