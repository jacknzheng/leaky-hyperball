import os
from pathlib import Path
import math,json
import numpy as np
os.environ.setdefault('MPLCONFIGDIR',str(Path('work/mpl-cache').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
root=Path('outputs/muon-radial')
mats=['attn.q.weight','attn.k.weight','attn.v.weight','attn.proj.weight','mlp.fc.weight','mlp.proj.weight']
names=['Query (Q)','Key (K)','Value (V)','Output projection','Expansion (4×)','Projection back']
modes=[('hyperradius-runpod','Learned radius','#007680','-'),('postnorm','Fixed radius','#a44b24','--')]
weights={}; blocks={}; steps={}
for mode,*_ in modes:
    folder=root/'runs'/f's0-lr0.0275-{mode}'
    logs=[json.loads(l) for l in (folder/'norms.jsonl').open()]
    steps[mode]=[r['step'] for r in logs]
    keys=[[f'blocks.{b}.{m}' for m in mats] for b in range(12)]
    assert all(set(r['matrices'])=={k for group in keys for k in group} for r in logs)
    weights[mode]=np.array([[[r['matrices'][k]['weight_post'] for k in group] for group in keys] for r in logs])
    blocks[mode]=np.linalg.norm(weights[mode],axis=2)
    if mode=='hyperradius-runpod':
        assert np.allclose(np.linalg.norm(blocks[mode],axis=1),[r['muon_weight_norm_post'] for r in logs])
learn,fixed=[m[0] for m in modes]
assert np.array_equal(weights[learn][0],weights[fixed][0])
pct=100*(blocks[learn][-1]/blocks[learn][0]-1)
print(list(enumerate(np.round(pct,2))), 'limits', np.min(blocks[learn]),np.max(blocks[learn]))
handles=[Line2D([0],[0],color=color,ls=style,lw=2.3,label=label) for _,label,color,style in modes]
fig,axes=plt.subplots(3,4,figsize=(12,7.3),sharex=True,sharey=True)
fig.subplots_adjust(left=.077,right=.985,top=.765,bottom=.11,hspace=.62,wspace=.18)
fig.text(.077,.942,'Weight norm by transformer block',size=20,weight='bold')
fig.text(.077,.891,'Seed 0  ·  peak Muon LR 0.0275  ·  each block combines four causal self-attention matrices and two feed-forward (MLP) matrices',size=11)
fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.068,.877),frameon=False,ncol=2)
for b,ax in enumerate(axes.flat):
    for mode,label,color,style in modes: ax.plot(steps[mode],blocks[mode][:,b],style,color=color,lw=1.9)
    ax.set_title(f'Block {b}\nAttention + MLP',loc='left',fontsize=9.4,weight='bold')
    ax.set_title(f'{pct[b]:+.1f}%',loc='right',fontsize=10,color='#006873')
    ax.grid(axis='y',alpha=.18);ax.spines[['top','right']].set_visible(False)
    ax.set_xticks([1000,2000,3250]);ax.yaxis.set_major_locator(MaxNLocator(nbins=4,integer=True))
fig.text(.018,.45,'Weight norm after update',rotation=90,va='center',fontsize=11)
fig.text(.52,.033,'Training update',ha='center',fontsize=11)
fig.savefig(root/'weight-norm-by-block-seed0.png',dpi=160,bbox_inches='tight',pad_inches=.16)
fig,axes=plt.subplots(12,6,figsize=(12.2,14.5),sharex=True,sharey='col')
fig.subplots_adjust(left=.08,right=.985,top=.90,bottom=.045,hspace=.19,wspace=.33)
fig.text(.08,.973,'Weight norms of all 72 Muon matrices',weight='bold',size=19)
fig.text(.08,.948,'Seed 0  ·  each column shares a weight-norm scale across all blocks',size=11)
fig.legend(handles=handles,bbox_to_anchor=(.55,.976),loc='upper left',frameon=False,ncol=2)
for lo,hi,title in [(0,3,'Causal self-attention'),(4,5,'Feed-forward network (MLP)')]:
    left=axes[0,lo].get_position().x0
    right=axes[0,hi].get_position().x1
    fig.text((left+right)/2,.923,title,ha='center',size=12,weight='bold')
    fig.add_artist(Line2D([left,right],[.918,.918],transform=fig.transFigure,color='#76868e',lw=.8))
for b in range(12):
    for j,ax in enumerate(axes[b]):
        for mode,label,color,style in modes:
            ax.plot(steps[mode],weights[mode][:,b,j],style,color=color,lw=1.15)
        if b==0: ax.set_title(names[j],size=10,weight='bold')
        if j==0: ax.set_ylabel(f'Block {b}',size=9)
        ax.yaxis.set_major_locator(MaxNLocator(3));ax.tick_params(labelsize=7,length=2,pad=1)
        ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',alpha=.14);ax.set_xticks([1000,3250])
fig.text(.52,.015,'Training update',ha='center')
fig.savefig(root/'weight-norm-by-matrix-seed0.png',dpi=155)
