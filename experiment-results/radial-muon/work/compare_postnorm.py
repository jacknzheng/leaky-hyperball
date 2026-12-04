import csv
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
os.environ.setdefault("MPLCONFIGDIR",str(Path("work/mpl-cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root=Path("outputs/muon-radial")
series={}
losses={}
prior={int(r["step"]):float(r["update_to_weight"]) for r in csv.DictReader((root/"muon-update-to-weight-0275.csv").open()) if r["seed"]=="0"}
for method in ("adaptive","postnorm"):
    folder=root/"runs"/f"s0-lr0.0275-{method}"
    console=(folder/"console.log").read_text()
    result=json.loads((folder/"result.json").read_text())
    assert result["ok"] and result["checkpoint"]
    if method=="postnorm":
        assert 'start=975 mode=postnorm stop=3250' in console
    losses[method]={int(t):float(v) for t,v in re.findall(r'^step:(\d+)/3250 val_loss:([\d.]+)',console,re.M)}
    assert result["val_loss"] == losses[method][3250]
    records=[json.loads(l) for l in (folder/"norms.jsonl").read_text().splitlines()]
    series[method]={r["step"]:r for r in records if r["step"]>=976}
assert list(series["adaptive"])==list(series["postnorm"])
a=series["adaptive"][976]["matrices"]
h=series["postnorm"][976]["matrices"]
assert a.keys()==h.keys() and len(h)==72
for fld in ["weight_pre","grad_norm","q_norm","w_dot_q"]:
    mismatch=sum(a[k][fld]!=h[k][fld] for k in h)
    print("first update mismatch",fld,mismatch)
    assert mismatch == 0
rows=[]
for t in series["adaptive"]:
    row={"update":t}
    for method in series:
        r=series[method][t]
        m=list(r["matrices"].values())
        w=math.hypot(*(i["weight_pre"] for i in m))
        row[method+"_weight_pre"]=w
        row[method+"_weight_post"]=math.hypot(*(i["weight_post"] for i in m))
        row[method+"_step_ratio"]=prior[t] if method=="adaptive" else math.hypot(*(i["update_norm"] for i in m))/w
        row[method+"_val_loss"]=losses[method].get(t,"")
        row[method+"_step_ratio_per_lr"]=row[method+"_step_ratio"]/r["lr"]
        assert r["mode"]==method
    assert series["adaptive"][t]["lr"]==series["postnorm"][t]["lr"]
    row["lr"]=r["lr"]
    row["ratio_pct_difference"]=100*(row["postnorm_step_ratio"]/row["adaptive_step_ratio"]-1)
    rows.append(row)
with (root/"postnorm-vs-muonc-seed0.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader(); writer.writerows(rows)
for row in rows:
    if row["update"] in (976,1000,2000,3000,3200,3250):
        print(row)
print("ratio delta range",min(r["ratio_pct_difference"] for r in rows),max(r["ratio_pct_difference"] for r in rows))
for method in series:
    print(method,"norm change percent",100*(rows[-1][method+"_weight_post"]/rows[0][method+"_weight_pre"]-1))

fig,axes=plt.subplots(2,2,figsize=(10.8,6.7))
fig.subplots_adjust(top=.80,bottom=.095,left=.09,right=.97,wspace=.29,hspace=.53)
fig.text(.09,.945,"Modified MuonH and MuonC from the same checkpoint",size=17,weight="bold",color="#203846")
fig.text(.09,.9,"Seed 0   ·   peak LR 0.0275   ·   first distinct update 976   ·   72 Muon matrices",size=11)
common=sorted(set(losses["adaptive"]) & set(losses["postnorm"]))
common=[t for t in common if t>=976]
ts=[r["update"] for r in rows]
for method,c,ls,label in [("adaptive","#853d93","--","MuonC"),("postnorm","#007a76","-","Modified MuonH")]:
    axes[0,0].plot(common,[losses[method][t] for t in common],color=c,ls=ls,lw=1.9,label=label)
    axes[0,1].plot(ts,[r[method+"_step_ratio"] for r in rows],color=c,ls=ls,lw=1.9)
axes[1,0].plot(common,[losses["postnorm"][t]-losses["adaptive"][t] for t in common],'.-',ms=4,color="#406177")
axes[1,1].plot(ts,[r["ratio_pct_difference"] for r in rows],color="#406177")
for ax in axes[1]:
    ax.axhline(0,lw=.8,ls=":",color="gray")
axes[0,1].yaxis.set_major_formatter(PercentFormatter(1,decimals=2))
axes[1,1].yaxis.set_major_formatter(PercentFormatter(100,decimals=2))
for ax,title in zip(axes.flat,["Validation loss","One-step update / weight norm","Loss difference · modified MuonH minus MuonC","Relative update size · % difference vs. MuonC"]):
    ax.set_title(title,loc="left",size=11,weight="bold")
    ax.set(xlim=(950,3270),xticks=[1000,1750,2500,3250],xlabel="Training update")
    ax.grid(axis="y",alpha=.18); ax.spines[["right","top"]].set_visible(False)
fig.legend(*axes[0,0].get_legend_handles_labels(),bbox_to_anchor=(.075,.897),loc="upper left",frameon=False,ncol=2)
fig.savefig(root/"postnorm-vs-muonc-seed0.png",dpi=175)
