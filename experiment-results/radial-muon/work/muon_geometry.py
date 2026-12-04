import os, math
from pathlib import Path
os.environ["MPLCONFIGDIR"]=str(Path("work/mpl-cache").resolve())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
fig,(a,b)=plt.subplots(1,2,figsize=(10.2,3.85),gridspec_kw={'width_ratios':[.88,1.22]})
fig.subplots_adjust(left=.045,right=.96,top=.80,bottom=.12,wspace=.15)
ink='#233a47'; teal='#007966'; violet='#8c4398'; gray='#8c9aa2'
fig.text(.045,.933,'One tentative step, two ways to correct it',size=17,weight='bold',color=ink)
def arrow(ax,start,end,color,lw=2):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=13,lw=lw,color=color,shrinkA=0,shrinkB=0,zorder=4))
for ax in (a,b):
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('Shared Muon step' if ax is a else 'Magnified corrections from V',loc='left',size=12,weight='bold',color=ink)
    y=np.linspace(-.98,.98,12000)
    ax.plot(np.sqrt(1-y*y),y,'--',color=gray,lw=1.3)
def label(ax,xy,offset,txt,col=ink,align='left'):
    ax.annotate(txt,xy,xytext=offset,textcoords='offset points',color=col,fontsize=10,ha=align,va='center',zorder=6)
W=(1,0); V=(1,-.1); H=(1/math.sqrt(1.01),-.1/math.sqrt(1.01)); C=(.995,-.1)
a.set(xlim=(-.08,1.22),ylim=(-.45,.38))
arrow(a,(0,0),W,ink)
arrow(a,W,V,ink)
a.scatter([0,1],[0,0],s=19,color=ink,zorder=5)
a.scatter(*V,s=24,color=ink,zorder=5)
label(a,(0,0),(0,-14),'Origin')
label(a,W,(0,12),'W = (1, 0)',align='center')
label(a,V,(-2,-15),'V = (1, −0.1)',align='right')
a.text(.16,.16,'Old weight direction →',color=ink,fontsize=10)
label(a,(math.sqrt(1-.34**2),-.34),(-4,-12),'Unit circle',gray,'right')
b.set(xlim=(.9931,1.00115),ylim=(-.10175,-.09785))
arrow(b,V,H,teal);arrow(b,V,C,violet)
b.scatter(*V,s=28,color=ink,zorder=5)
label(b,V,(3,-13),'V')
label(b,H,(8,18),'Modified MuonH',teal)
label(b,H,(8,5),'(0.995037, −0.099504)',teal)
label(b,C,(8,-22),'MuonC',violet)
label(b,C,(8,-35),'(0.995000, −0.100000)',violet)
fig.text(.045,.055,'Dashed arc = weights of length 1. Both panels preserve angles; the right panel enlarges the region around V.',size=9,color='#455965')
fig.savefig('outputs/muon-radial/muonh-vs-muonc-geometry.png',dpi=180)
