"""Show the targeting mechanism and full-match win rates on their respective samples."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


def main(folder):
    native=json.loads((folder/"remembered-contacts.json").read_text())["stats"]
    games=json.loads((folder/"qualification/results.json").read_text())
    fig,(left,right)=plt.subplots(1,2,figsize=(11.6,4.9))
    fig.subplots_adjust(left=.065,right=.97,bottom=.20,top=.72,wspace=.26)
    fig.text(.065,.92,"Remembering who the pass is for",fontsize=23,weight="bold",color="#163240")
    fig.text(.065,.84,"Inkling 2 Mini  ·  Hard 11v11",fontsize=12,color="#506773")
    old,new="#647b88","#007e71"
    for ax in (left,right):
        ax.grid(axis="y",color="#dbe4e7",lw=.7)
        ax.spines[:].set_visible(False);ax.set_axisbelow(True)
        ax.tick_params(length=0,labelsize=9,colors="#465e69",pad=5)
    left.set_title("30 identical pass requests",loc="left",fontsize=13,weight="bold",color="#163240")
    for i,k in enumerate(("kicks","native_target","received")):
        for off,group,color in ((-.18,"without_memory",old),(.18,"with_memory",new)):
            v=native[group][k]
            left.bar(i+off,v,width=.31,color=color)
            left.text(i+off,v+.7,str(v),ha="center",color=color,weight="bold",fontsize=10)
    left.set_ylim(0,30);left.set_yticks([0,10,20,30])
    left.set_xticks(range(3),["Short kick\nmade","Engine targeted\nnamed teammate","Named teammate\nreceived"])
    right.set_title("40 independent full matches",loc="left",fontsize=13,weight="bold",color="#163240")
    for i,(cohort,metric) in enumerate((("first","wins"),("first","clean_wins"),("second","wins"),("second","clean_wins"))):
        for off,group,color in ((-.18,"usual",old),(.18,"trained",new)):
            v=games["groups"][cohort]["stats"][group][metric]/20
            right.bar(i+off,v,width=.31,color=color)
            right.text(i+off,v+.025,f"{v:.0%}",ha="center",color=color,weight="bold",fontsize=9)
    right.axvline(1.5,color="#a2b4bb",linestyle="--",lw=.7)
    right.set_ylim(0,1.06);right.set_yticks([0,.25,.5,.75,1]);right.yaxis.set_major_formatter(PercentFormatter(1,0))
    right.set_xticks(range(4),["Wins","Clean wins","Wins","Clean wins"])
    for x,t in ((.24,"First 20 fixtures"),(.76,"Second 20 fixtures")):
        right.text(x,-.19,t,transform=right.transAxes,ha="center",fontsize=9,color="#465e69")
    fig.legend([Line2D([],[],marker="s",ls="",color=c,ms=9) for c in (old,new)],
               ["Previous version in each test","With receiver memory"],
               loc="center right",bbox_to_anchor=(.974,.85),frameon=False,ncol=2,fontsize=10,handlelength=1)
    dest=folder/"pass-memory-results.png";fig.savefig(dest,dpi=160,facecolor="white");plt.close(fig)
    print(dest,flush=True)


if __name__=="__main__":main(Path(sys.argv[1]))
