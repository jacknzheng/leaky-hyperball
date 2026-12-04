from pathlib import Path
import csv, json, math, os
from statistics import mean
os.environ.setdefault("MPLCONFIGDIR", str(Path("work/mpl-cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
root=Path("outputs/muon-radial")
data={}
rows=[]
errors=[]
for seed in range(7):
    path=root / "runs" / f"s{seed}-lr0.0275-adaptive" / "norms.jsonl"
    records=[json.loads(line) for line in path.read_text().splitlines()]
    for r in records:
        delta2=[]
        algebra=[]
        w2=[]
        for m in r["matrices"].values():
            a,b=m["weight_pre"],m["weight_post"]
            angle=m["angle_radians"]
            assert angle is not None or min(a,b)==0
            # Stable chord length from both measured norms and the measured angle.
            delta2.append((a-b)**2 + 4*a*b*math.sin((angle or 0)/2)**2)
            w2.append(a*a)
            lam=m["decay"]
            algebra.append(r["lr"]**2*(m["q_norm"]**2 + 2*lam*m["w_dot_q"] + (lam*a)**2))
        den=math.sqrt(sum(w2))
        step_norm=math.sqrt(sum(delta2))
        ratio=step_norm/den
        algebra_ratio=math.sqrt(sum(algebra))/den
        errors.append(abs(algebra_ratio/ratio-1))
        rows.append(dict(seed=seed,step=r["step"],muon_lr=r["lr"],muon_weight_norm_pre=den,
                         muon_update_norm=step_norm,update_to_weight=ratio,update_to_weight_per_lr=ratio/r["lr"],
                         formula_update_to_weight=algebra_ratio))
        data.setdefault(r["step"],[]).append(rows[-1])
assert len(data)==132 and all(len(v)==7 for v in data.values())
with (root/"muon-update-to-weight-0275.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
steps=sorted(data)
def avg(t,k): return mean(r[k] for r in data[t])
for t in [1,25,975,976,2000,2500,3050,3200,3250]: print(t,avg(t,"update_to_weight"),avg(t,"muon_lr"),avg(t,"update_to_weight_per_lr"))
print("max relative disagreement",max(errors))
cool=[t for t in steps if t>=976]
k0=avg(976,"update_to_weight_per_lr")
print("range",min(avg(t,"update_to_weight_per_lr") for t in cool),max(avg(t,"update_to_weight_per_lr") for t in cool))
plt.rcParams.update({"font.size":10.5,"axes.spines.top":False,"axes.spines.right":False,"axes.titlelocation":"left","axes.titleweight":"bold"})
fig,axes=plt.subplots(1,2,figsize=(10.8,4.25))
fig.subplots_adjust(left=.085,right=.974,top=.78,bottom=.2,wspace=.35)
fig.text(.085,.928,"Relative Muon update size across seven seeds",weight="bold",size=17,color="#1d3745")
fig.text(.085,.854,"72 matrices combined per run   ·   peak LR 0.0275   ·   shading shows the seed range",color="#425a64")
for ax,ts,k in [(axes[0],steps,"update_to_weight"),(axes[1],cool,"update_to_weight_per_lr")]:
    ax.fill_between(ts,[min(r[k] for r in data[t]) for t in ts],[max(r[k] for r in data[t]) for t in ts],color="#146785",alpha=.19,lw=0)
    ax.plot(ts,[avg(t,k) for t in ts],color="#146785",lw=2,label="Mean relative update")
    ax.grid(axis="y",alpha=.20)
    ax.set_xlabel("Training step")
axes[0].plot(steps,[k0*avg(t,"muon_lr") for t in steps],color="#c1601e",linestyle="--",lw=1.7,label="LR scaled to match step 976")
axes[0].axvline(976,ls=":",lw=1,color="#66757e")
axes[0].set(title="Update / weight",ylabel="One-step change (% of weight norm)",xlim=(0,3280),ylim=(0,None),xticks=[0,976,2000,3250])
axes[0].yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
axes[0].legend(loc="upper right",frameon=False,fontsize=9)
axes[1].set(title="During cooldown",ylabel="(Update / weight) ÷ Muon LR",xlim=(950,3280),xticks=[976,1750,2500,3250])
axes[1].ticklabel_format(useOffset=False,axis="y")
fig.savefig(root/"muon-update-to-weight-0275.png",dpi=180)
