"""Plot full-match results for each policy across the matched groups of hard opponents."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from confirm_spaced_clean_results import OUT, SOURCE
from play_crowded_warning import read


def main():
    data=[("Discovery",read(SOURCE/"screen.json"))]
    for phase,title in (("first","Fresh 1"),("second","Fresh 2")):
        if (OUT/(phase+".json")).exists():data.append((title,read(OUT/(phase+".json"))))
    for _,r in data:
        assert all(len(scores)==40 for scores in r["scores"].values())
    random_result=SOURCE/"random-seed-check/comparison.json"
    if random_result.exists():
        extra=read(random_result);pairs=extra["pairs"];assert len(pairs)==20
        data.append(("Random 1",dict(totals=dict(current=extra["prior"],warning=extra["selected"]),
                                   scores=dict(current=[p[1] for p in pairs],warning=[p[2] for p in pairs]))))
    repeat=SOURCE/"random-seed-check/repeat-40/result.json"
    if repeat.exists():
        extra=read(repeat);assert len(extra["scores"]["prior"])==40
        data.append(("Random 2",dict(totals=dict(current=extra["totals"]["prior"],warning=extra["totals"]["spaced"]),
                            scores=dict(current=extra["scores"]["prior"],warning=extra["scores"]["spaced"]))))
    count=len(data);sizes=np.array([len(r["scores"]["current"]) for _,r in data])
    fig,axs=plt.subplots(2,2,figsize=(10.4,7.4))
    fig.subplots_adjust(left=.09,right=.97,top=.78,bottom=.13,wspace=.28,hspace=.64)
    fig.text(.09,.94,"Inkling against hard opponents",fontsize=23,fontweight="bold",color="#203e46")
    fig.text(.09,.885,"Both versions played every fixture. Point labels give the number of wins or goals in each group.",
             fontsize=10.3,color="#455c64")
    colors={"current":"#657783","warning":"#086e5c"}
    for ax,(metric,title) in zip(axs.flat,[("wins","Win rate"),("clean_wins","Clean-win rate"),
                                          ("goals_for","Goals scored per match"),("goals_against","Goals conceded per match")]):
        rates=metric in ("wins","clean_wins")
        for idx,(name,color) in enumerate(colors.items()):
            vals=[r["totals"][name][metric] for _,r in data]
            yy=np.array(vals)/sizes*(100 if rates else 1)
            xx=np.arange(count)+(idx-.5)*.045
            ax.plot(xx,yy,color=color,marker=("o","D")[idx],lw=2.1,ms=6)
            for i,(x,y) in enumerate(zip(xx,yy)):
                other=data[i][1]["totals"]["warning" if not idx else "current"][metric]
                above=vals[i]>other or vals[i]==other and idx
                ax.annotate(str(vals[i]),(x,y),xytext=(0,8 if above else -15),textcoords="offset points",ha="center",
                            color=color,fontsize=9,fontweight="bold")
        ax.set_xticks(range(count),[f"{k}\n{n} games" for (k,_),n in zip(data,sizes)],fontsize=8.5);ax.set_xlim(-.3,count-.7)
        if rates:
            ax.set(ylim=(0,105),yticks=[0,25,50,75,100],yticklabels=["0%","25%","50%","75%","100%"])
        else:
            highest=max(r["totals"][a][metric]/n for (_,r),n in zip(data,sizes) for a in colors)
            ax.set_ylim(0,np.ceil(highest*2+.5)/2)
        ax.set_title(title,loc="left",color="#203e46",fontsize=13)
        ax.set_axisbelow(True);ax.grid(axis="y",alpha=.16);ax.tick_params(length=0,labelcolor="#475c65")
        for side in ("top","right","left"):ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#a8b9b9")
    fig.legend(handles=[Line2D([0],[0],color=colors[name],marker=marker,label=title) for name,marker,title in
                        (("current","o","Previous context"),("warning","D","Spaced prompt"))],
               loc="lower left",bbox_to_anchor=(.08,.005),ncol=2,frameon=False,fontsize=10)
    fig.savefig(OUT/"paired-hard-results.png",dpi=155,bbox_inches="tight");plt.close(fig)


if __name__=="__main__":main()
