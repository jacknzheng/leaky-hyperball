import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR",str(Path("work/mpl-cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
fig,axes=plt.subplots(1,2,figsize=(11.6,5.4))
fig.subplots_adjust(left=.045,right=.97,top=.75,bottom=.16,wspace=.15)
ink="#213948"; gray="#687780"; blue="#007a76"; purple="#853d93"
fig.text(.05,.938,"What gets rescaled after the same Muon step?",fontsize=19,weight="bold",color=ink)
fig.text(.05,.877,"Both start at W = (1, 0) and add −γQ = (0.2, 0.9), giving V = (1.2, 0.9).",fontsize=12,color=ink)
def arrow(ax,start,end,color,lw,style="-",order=2):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=15,
                                 linewidth=lw,color=color,linestyle=style,
                                 shrinkA=2,shrinkB=2,zorder=order))
for i,ax in enumerate(axes):
    ax.set(aspect="equal",xlim=(-.13,1.45),ylim=(-.17,1.16))
    ax.axis("off")
    ax.set_title(["Modified MuonH","MuonC"][i],loc="left",fontsize=15,color=[blue,purple][i],weight="bold")
    t=np.linspace(-.17,1.70,250)
    ax.plot(np.cos(t),np.sin(t),color="#a2b0b3",ls=(0,(3,3)),lw=1.5)
    ax.text(.08,1.03,"original radius = 1",size=9,color=gray)
    ax.scatter([0,1,1.2],[0,0,.9],color=ink,s=19,zorder=3)
    ax.text(-.02,-.09,"origin",color=gray,ha="center",size=9)
    ax.text(1.00,-.115,"W  (1, 0)",color=ink,ha="center",size=10)
    ax.text(1.19,.98,"V  (1.2, 0.9)",color=ink,ha="center",size=10)
    arrow(ax,(0,0),(1,0),ink,1.7)
    arrow(ax,(1,0),(1.2,.9),gray,1.7)
    ax.text(1.14,.39,"−γQ",color=gray,size=11)
axes[0].plot([0,1.2],[0,.9],ls=":",lw=1.6,color=blue)
arrow(axes[0],(1.2,.9),(.8,.6),blue,3.6,order=5)
axes[0].scatter(.8,.6,color=blue,s=30,zorder=6)
axes[0].annotate("(0.8, 0.6)",(.8,.6),xytext=(-5,12),textcoords="offset points",ha="right",size=12,color=blue,weight="bold")
arrow(axes[1],(1.2,.9),(.575,.9),purple,3.6,order=5)
axes[1].scatter(.575,.9,color=purple,s=30,zorder=6)
axes[1].annotate("(0.575, 0.9)",(.575,.9),xytext=(-3,-17),textcoords="offset points",ha="right",size=12,color=purple,weight="bold")
for x,title,sub,color in [(0.06,"Scale V itself:  W′ = (2/3)V","Both coordinates shrink. The direction of V is preserved.",blue),
                         (.55,"Subtract along W:  W′ = V − 0.625W","Only x changes here, because the old W is horizontal.",purple)]:
    fig.text(x,.103,title,fontsize=13,weight="bold",color=color)
    fig.text(x,.052,sub,fontsize=10,color=ink)
fig.savefig("outputs/muon-radial/old-weight-vs-new-weight.png",dpi=170,bbox_inches="tight",pad_inches=.18)
