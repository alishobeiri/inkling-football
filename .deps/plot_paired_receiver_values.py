"""Plot paired effects on 30-second goal difference with match-level uncertainty."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    return json.loads(path.read_text())


def plot(folder,dest):
    archive=read(folder/"results.json")["scores"]
    extra=read(folder/"multiple-receivers/archived.json")["scores"]["multiple"]
    fresh=read(folder/"prospective/result.json")["scores"]
    fresh_extra=read(folder/"multiple-receivers/prospective.json")["scores"]["multiple"]
    names=("Receiving zone","Zone and role","Zone, role and player","All plausible receivers")
    keys=("location","role","player")
    blocks=[
        [archive[k]["all"]["effect"] for k in keys]+[extra["goals"]["over_nearest"]],
        [fresh[k]["effect"] for k in keys]+[fresh_extra["goals"]["over_nearest"]]]
    fig,ax=plt.subplots(figsize=(9.8,4.8))
    fig.patch.set_facecolor("#faf9f4")
    ax.set_facecolor("#faf9f4")
    fig.subplots_adjust(left=.26,right=.96,top=.77,bottom=.19)
    fig.text(.06,.93,"Which pass rankings improve goal difference?",weight="bold",fontsize=18,color="#183536")
    fig.text(.06,.86,"Each choice starts from exactly the same match state as the nearest short pass.",fontsize=11,color="#345351")
    colors=("#658596","#007260")
    for b,(offset,group) in enumerate(zip((.11,-.11),blocks)):
        for j,v in enumerate(group):
            x=100*v["mean"];lo,hi=[100*l for l in v["interval"]]
            ax.errorbar(x,3-j+offset,xerr=[[x-lo],[hi-x]],fmt="o" if b==0 else "D",markersize=5.5,
                        elinewidth=1.8,capsize=3,color=colors[b],label=("80 archived positions" if b==0 else "40 fresh positions") if j==0 else None)
    ax.axvline(0,color="#6d7977",linewidth=.9,linestyle="--",zorder=0)
    ax.set_yticks(range(4),names[::-1])
    ax.tick_params(length=0,labelsize=10,colors="#243e3d")
    ax.grid(axis="x",linewidth=.6,color="#dfe5df");ax.set_axisbelow(True)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.set_ylim(-.45,3.7)
    ax.set_xlabel("Extra net goals in the next 30 seconds per 100 pass choices",fontsize=10,labelpad=9)
    ax.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.50,.995),fontsize=9,borderaxespad=-.9)
    fig.text(.06,.04,"Whiskers show 95% intervals from resampling whole match positions. Zero is the nearest-short-pass result.",fontsize=9,color="#345351")
    fig.savefig(dest,dpi=155,facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__=="__main__":
    plot(Path(sys.argv[1]),Path(sys.argv[2]))
