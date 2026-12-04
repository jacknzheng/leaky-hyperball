from pathlib import Path
import csv, json, math, os
from statistics import mean
from collections import defaultdict
os.environ['MPLCONFIGDIR']=str(Path('work/mpl-cache').resolve())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path('outputs/muon-radial')
ref=Path('../referenced-chatgpt-conversation-this-is-an-3/outputs/muon-reference-sweep')
fields=['hidden_weight_norm','hidden_grad_norm','hidden_q_weight_ratio','hidden_grad_weight_ratio','lambda_mean','b_mean']
data=defaultdict(dict)
for r in csv.DictReader((ref/'curves.csv').open()):
    if float(r['peak_lr'])==.025 and int(r['step'])>=900:
        data[r['mode'],int(r['step'])][int(r['seed'])]=[float(r[k]) for k in fields]
for seed in [0,1]:
    src=out/'runs'/f's{seed}-lr0.025-adaptive'/'norms.jsonl'
    logs=[json.loads(l) for l in src.read_text().splitlines()]
    if seed==0:
        logs=[json.loads(l) for l in (out/'reference-prefix/norms.jsonl').read_text().splitlines() if json.loads(l)['step']<=975]+logs
    for r in logs:
        s=r['step']
        if s<900:continue
        ms=list(r['matrices'].values())
        assert len(ms)==72
        w=math.hypot(*(m['weight_pre'] for m in ms))
        g=math.hypot(*(m['grad_norm'] for m in ms))
        q=math.hypot(*(m['q_norm'] for m in ms))
        bs=[m['w_dot_q']/m['weight_pre']**2 for m in ms]
        for m,b in zip(ms,bs):
            expected=.5*r['lr']*(m['q_norm']/m['weight_pre'])**2-b if s>=976 else .05
            assert math.isclose(expected,m['decay'],abs_tol=1e-7,rel_tol=1e-5)
        data['adaptive',s][seed]=[w,g,q/w,g/w,mean(m['decay'] for m in ms),mean(bs)]
modes={'baseline':('Fixed decay','#536879','-'),'scheduled':('LR-proportional decay','#bd7429','-'),
       'radial':('Reference radial · linked chat','#168477','-'),'adaptive':('Norm-preserving radial · this chat','#853fa0','--')}
fig,axes=plt.subplots(2,3,figsize=(12.8,6.8),sharex=True)
fig.subplots_adjust(left=.085,right=.983,top=.795,bottom=.13,wspace=.34,hspace=.35)
fig.text(.085,.948,'Two radial corrections during Muon cooldown',fontsize=18,weight='bold',color='#203746')
fig.text(.085,.897,'Peak LR 0.025   ·   seeds 0 and 1   ·   72 hidden matrices   ·   cooldown starts after update 975',fontsize=11,color='#425867')
labels=['Hidden weight norm','Raw gradient norm','Muon proposal / weight norm','Gradient / weight norm','Mean decay coefficient λ','Mean radial coefficient b']
outrows=[]
for method,(label,color,ls) in modes.items():
    steps=sorted(s for m,s in data if m==method)
    vals=[]
    for s in steps:
        pts=data[method,s]
        assert set(pts)=={0,1}
        val=[mean(pair) for pair in zip(pts[0],pts[1])]
        vals.append(val)
        outrows.append(dict(method=method,update=s,**dict(zip(fields,val))))
    print(method, 'step975',vals[steps.index(975)], 'step3250',vals[-1])
    for j,ax in enumerate(axes.flat): ax.plot(steps,[v[j] for v in vals],color=color,ls=ls,lw=2,label=label)
for j,(ax,label) in enumerate(zip(axes.flat,labels)):
    ax.set_title(label,loc='left',fontsize=12,weight='bold')
    ax.axvline(975,ls=':',color='0.52',lw=1)
    ax.set_xlim(900,3250);ax.set_xticks([1000,1750,2500,3250]);ax.grid(alpha=.17)
    ax.spines[['right','top']].set_visible(False)
    if j>=3: ax.set_xlabel('Training update')
axes[1,0].ticklabel_format(axis='y',style='sci',scilimits=(0,0))
fig.legend(*axes[0,0].get_legend_handles_labels(),bbox_to_anchor=(.078,.876),loc='upper left',ncol=4,frameon=False,fontsize=10)
fig.text(.085,.025,'Norm ratios combine all matrix entries within each seed. λ and b are averaged per matrix. All curves then average the two seeds.',size=9,color='#425867')
fig.savefig(out/'radial-corrections-cooldown-025.png',dpi=170)
with (out/'radial-corrections-cooldown-025.csv').open('w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=outrows[0]);wr.writeheader();wr.writerows(outrows)
