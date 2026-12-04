from pathlib import Path
import csv,re,os
os.environ.setdefault('MPLCONFIGDIR',str(Path('work/mpl-cache').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
base=Path('outputs/muon-radial')
data=list(csv.DictReader((base/'measurements.csv').open()))
fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained')
names={'baseline':'Constant MuonW','scheduled':'LR-proportional','adaptive':'Approximate radial','exact':'Exact radial'}
for mode,color in zip(names,('#3d4752','#388bad','#ba6739','#378065')):
    run='s0-lr0.025-'+mode
    rows=[r for r in data if r['run']==run and int(r['step'])>=975]
    if not rows: continue
    loss=[(int(k),float(v)) for k,v in re.findall(r'^step:(\d+)/3250 val_loss:([\d.]+)',(base/'runs'/run/'console.log').read_text(),re.M) if int(k)>=975]
    axes[0,0].plot(*zip(*loss),color=color,lw=1.7,label=names[mode])
    for ax,key in [(axes[0,1],'muon_weight_post'),(axes[1,0],'raw_grad_norm'),(axes[1,1],'median_angle_rad')]:
        ax.plot([int(r['step']) for r in rows],[float(r[key]) for r in rows],color=color,lw=1.5,alpha=.85)
for ax,y in zip(axes.flat,['Validation loss','Combined Muon weight norm','Raw gradient norm · whole model','Median matrix rotation · radians']):
    ax.set(xlabel='Completed updates',ylabel=y,xlim=(950,3280))
    ax.grid(alpha=.16); ax.spines[['right','top']].set_visible(False)
axes[1,1].set_yscale('log')
axes[0,0].legend(fontsize=8)
fig.suptitle('Track 3 cooldown  |  peak LR 0.025  |  seed 0',fontsize=15)
fig.savefig(base/'cooldown.png',dpi=170)
