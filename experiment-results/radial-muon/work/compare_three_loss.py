from pathlib import Path
from statistics import mean
import csv, re, os
os.environ["MPLCONFIGDIR"]=str(Path("work/mpl-cache").resolve())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

out=Path("outputs/muon-radial")
base=Path("/Users/jackzheng/ML/nanogpt-speedrun/modded-nanogpt/records/track_3_optimization/results")
groups=[
    ("Muon",sorted((base/"20260610_tuned_baseline_3250").glob("*.txt")),"#365fa0","--","o",3.278659),
    ("MuonH",sorted((base/"20260611_muonh_tuned_aux_3250").glob("*.txt")),"#a85722",":","s",3.278635),
    ("Radial-corrected Muon",[out/"runs"/f"s{i}-lr0.0275-adaptive"/"console.log" for i in range(7)],"#007e6a","-","D",3.275972857142857)]
fig,(wide,zoom)=plt.subplots(1,2,figsize=(11,4.9),gridspec_kw={"width_ratios":[1,1.15]})
fig.subplots_adjust(left=.077,right=.974,top=.747,bottom=.22,wspace=.25)
fig.text(.077,.928,"Validation loss on modded-nanoGPT Track 3",size=19,weight="bold",color="#193647")
rows=[]
for name,files,color,style,marker,expected in groups:
    assert len(files)==(7 if name.startswith("Radial") else 10)
    curves=[]
    for path in files:
        samples=re.findall(r"^step:(\d+)/3250 val_loss:([0-9.]+)",path.read_text(),re.M)
        curve={int(s):float(l) for s,l in samples}
        assert len(curve)==len(samples) and 0 in curve and 3250 in curve, path
        curves.append(curve)
    steps=sorted(set.intersection(*(set(c) for c in curves)))
    vals=[mean(c[t] for c in curves) for t in steps]
    assert abs(vals[-1]-expected)<1e-9
    print(name,len(steps),[s for s in steps if s>=3125],vals[-1])
    rows.extend((name,len(files),s,v) for s,v in zip(steps,vals))
    wide.plot(steps,vals,c=color,ls=style,lw=2.2,label=f"{name} ({len(files)} runs)")
    late=[(s,v) for s,v in zip(steps,vals) if s>=3125]
    zoom.plot(*zip(*late),c=color,ls=style,lw=2.2,marker=marker,ms=5.3,
              mfc="white" if name=="MuonH" else color,clip_on=False)
fig.legend(*wide.get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.069,.893),ncol=3,frameon=False,fontsize=11)
for ax,title in [(wide,"All 3,250 steps"),(zoom,"Final 125 steps")]:
    ax.set_title(title,loc="left",size=12,weight="bold",pad=10)
    ax.set_xlabel("Training step")
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#9ca9b3")
    ax.grid(axis="y",alpha=.2)
wide.set(xlim=(0,3270),ylim=(3.18,11.7),yscale="log",ylabel="Mean validation loss (log scale)")
wide.set_xticks([0,1000,2000,3250])
wide.set_yticks([3.3,4,5,7,10],["3.3","4","5","7","10"])
wide.minorticks_off()
zoom.set(xlim=(3122,3253),xticks=[3125,3150,3175,3200,3225,3250],ylabel="Mean validation loss")
zoom.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
zoom.axhline(3.28,color="#60707a",ls=(0,(3,4)),lw=.95,zorder=0)
zoom.text(3125,3.28013,"3.28 target",ha="left",va="bottom",fontsize=9,color="#526370")
fig.text(.077,.051,"Markers in the close-up show logged averages. MuonH was evaluated every 125 steps.",size=10,color="#475867")
fig.savefig(out/"validation-loss-vs-muon-muonh.png",dpi=180)
with (out/"validation-loss-vs-muon-muonh.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["optimizer","runs","step","mean_validation_loss"]);w.writerows(rows)
