from pathlib import Path
import csv,json,re,os
os.environ.setdefault('MPLCONFIGDIR',str(Path('work/mpl-cache').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
base=Path('outputs/muon-radial')
data=list(csv.DictReader((base/'measurements.csv').open()))
fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
colors=['#846394','#32827b','#1b476a','#bc7240','#ad405a']
for rate,color in zip(['0.0125','0.01768','0.025','0.03536','0.05'],colors):
    name='s0-lr'+rate+'-adaptive'
    d=base/'runs'/name
    if not (d/'result.json').is_file(): continue
    result=json.loads((d/'result.json').read_text())
    if not result['val_loss']: continue
    rows=[r for r in data if r['run']==name and int(r['step'])>=976]
    losses=[(int(k),float(v)) for k,v in re.findall(r'^step:(\d+)/3250 val_loss:([\d.]+)',(d/'console.log').read_text(),re.M) if int(k)>=975]
    axes[0,0].scatter(float(rate),result['val_loss'],color=color,s=38,zorder=3)
    axes[0,1].plot(*zip(*losses),color=color,lw=1.8,label=rate)
    for ax,key in [(axes[1,0],'muon_weight_post'),(axes[1,1],'muon_raw_grad_norm')]:
        ax.plot([int(r['step']) for r in rows],[float(r[key]) for r in rows],color=color,lw=1.6)
axes[0,0].set(xlabel='Peak Muon learning rate',ylabel='Final validation loss',xscale='log')
axes[0,0].set_xticks([.0125,.01768,.025,.03536,.05],['.0125','.01768','.025','.03536','.05'])
axes[0,0].minorticks_off()
for ax,y in zip([axes[0,1],axes[1,0],axes[1,1]],['Validation loss','Combined Muon matrix norm','Raw gradient norm · Muon matrices']):
    ax.set(xlabel='Completed updates',ylabel=y,xlim=(950,3275))
for ax in axes.flat:
    ax.grid(alpha=.16); ax.spines[['right','top']].set_visible(False)
axes[0,1].legend(title='Peak LR',fontsize=8)
fig.suptitle('Radial-corrected Muon during Track 3 cooldown · seed 0',fontsize=15)
fig.savefig(base/'radial-sweep.png',dpi=160)
