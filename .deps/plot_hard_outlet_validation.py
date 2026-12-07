"""Plot the champion and learned pass-offer policy on the same three hard fixture sets."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


def plot(study):
    qualification=study/"qualification/result.json"
    final=json.loads(qualification.read_text()) if qualification.is_file() else None
    mode=final["challenger"] if final else "learned"
    phase=json.loads((study/(mode+"-results.json")).read_text())
    confirm=json.loads((study/"replication"/(mode+"-results.json")).read_text())
    blocks=[phase["groups"][k]["stats"] for k in ("development","confirmation")]+[confirm["summary"]["stats"]]
    labels=["First 20","Second 20","Fresh 20"]
    if final:
        blocks.extend(final["groups"][k]["stats"] for k in ("first","second"))
        labels=["1","2","3","4","5"]
    fig,axes=plt.subplots(2,2,figsize=(10.8,6.8))
    fig.subplots_adjust(left=.07,right=.965,top=.79,bottom=.10,hspace=.67,wspace=.25)
    fig.text(.07,.94,"Can a better first touch prevent goals?",fontsize=23,weight="bold",color="#152e3c")
    subtitle="Hard 11v11  ·  Each group pairs both players on the same 20 matches"
    if final:subtitle+="  ·  Groups 4 and 5 are the independent qualification"
    fig.text(.07,.885,subtitle,fontsize=11,color="#475e69")
    colors={"usual":"#697e8a","touch":"#007a70"}; markers={"usual":"o","touch":"D"}
    for ax,(metric,title,limit) in zip(axes.flat,[("wins","Matches won",20),
                                                  ("clean_wins","Wins without conceding",20),
                                                  ("goals_for","Goals scored",None),
                                                  ("goals_against","Goals conceded",None)]):
        peak=max(b[m][metric] for b in blocks for m in colors)
        ax.set_ylim(0,limit+1 if limit else peak*1.18+1)
        for i,b in enumerate(blocks):
            low,high=b["usual"][metric],b["touch"][metric]
            ax.plot([i-.085,i+.085],[low,high],color="#a7b9bb",lw=1.7,zorder=2)
            for side,x,val,alignment in (("usual",i-.085,low,"right"),("touch",i+.085,high,"left")):
                ax.scatter(x,val,marker=markers[side],s=44,color=colors[side],zorder=3)
                ax.annotate(str(val),(x,val),xytext=(-7 if side=="usual" else 7,0),textcoords="offset points",
                            ha=alignment,va="center",weight="bold",color=colors[side],fontsize=10)
        ax.set_xlim(-.55,len(blocks)-.45)
        ax.set_xticks(range(len(blocks)),labels)
        if final:ax.axvline(2.5,color="#99aab3",lw=.9,ls="--",zorder=0)
        if limit:
            ax.set_yticks([0,5,10,15,20])
        else:
            ax.yaxis.set_major_locator(MaxNLocator(4,integer=True))
        ax.set_title(title,loc="left",fontsize=13,weight="bold",color="#152e3c",pad=4)
        ax.grid(axis="y",color="#dfe7e9",lw=.7)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelsize=9,colors="#475e69",pad=4)
    fig.legend([Line2D([],[],color=colors[m],marker=markers[m],ls="",ms=7) for m in colors],
               ["Previous player",{"geometry":"Pass-or-carry prompt","rl":"RL-trained pass-or-carry prompt",
                                   "learned":"Learned first-touch offer"}[mode]],bbox_to_anchor=(.965,.85),loc="center right",
               frameon=False,ncol=2,handlelength=1.2,columnspacing=1.4)
    dest=study/"hard-first-touch-results.png"
    fig.savefig(dest,dpi=160,facecolor="white")
    plt.close(fig)
    print(dest)


if __name__=="__main__":
    import sys
    plot(Path(sys.argv[1]))
