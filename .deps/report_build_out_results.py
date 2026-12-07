"""Summarize fresh paired results, physical passes, and the origins of goals conceded."""
from collections import Counter
import json
from pathlib import Path
from random import Random
import sys

from match_store import load_match,save
from review_loft_concessions import origin
from test_scoreless_build_out import OUT,GROUPS


def paired_interval(differences):
    rng=Random(7826)
    n=len(differences)
    samples=sorted(sum(rng.choices(differences,k=n))/n for _ in range(10000))
    return [round(samples[q],3) for q in (249,9749)]


def analyze():
    checked=json.loads((OUT/"results.json").read_text())
    native=json.loads((OUT/"native-short-passes.json").read_text())["counts"]
    scores={};origins={};events={}
    for arm in ("usual","build"):
        scores[arm]=[];origins[arm]=Counter();events[arm]=Counter()
        for group,seeds in GROUPS.items():
            folder=OUT/group/arm
            for seed in seeds:
                g=load_match(folder/f"match-{seed}.json")
                scores[arm].append(g["score"])
                rows=[*g["decisions"],{"state":g["final_state"]}]
                for i in range(1,len(rows)):
                    last=rows[i-1]["state"]["score"]
                    current=rows[i]["state"]["score"]
                    if current[1]>last[1]:
                        src=origin(rows,i)
                        origins[arm][src["kind"]]+=1
                        events[arm]["goals_conceded_while_leading"]+=last[0]>last[1]
                    if last==[0,0] and current!=last:
                        events[arm]["opened_scoring" if current[0] else "conceded_first"]+=1
                events[arm]["scoreless_draws"]+=g["score"]==[0,0]
        assert sum(origins[arm].values())==checked[arm]["goals_against"]
    statistics={}
    for name,metric in (("wins",lambda gf,ga:int(gf>ga)),("clean_wins",lambda gf,ga:int(gf>0 and ga==0)),
                        ("goals_for",lambda gf,ga:gf),("goals_against",lambda gf,ga:ga)):
        delta=[metric(*b)-metric(*a) for a,b in zip(scores["usual"],scores["build"],strict=True)]
        statistics[name]=dict(total=sum(delta),mean_difference_interval=paired_interval(delta))
    result=dict(seeds=[s for grp in GROUPS.values() for s in grp],scores=scores,events=events,
                physical_short_passes=native,concession_origins=origins,paired_deltas=statistics)
    save(OUT/"diagnostics.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("seeds","scores")}))
    return result


def plot(data, destination=OUT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fg="#263941";primary="#007f73";control="#758494"
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.8))
    fig.subplots_adjust(left=.08,right=.97,bottom=.22,top=.70,wspace=.23)
    fig.text(.08,.93,f"Hard 11v11 on {len(data['scores']['usual'])} fresh fixtures",size=20,weight="bold",color=fg)
    fig.text(.08,.854,"The same checkpoints played both sets of fixtures. Each point includes all games through that seed.",size=10,color="#536774")
    for ax,title,metric in zip(axes,("Win rate","Clean-win rate"),(lambda gf,ga:gf>ga,lambda gf,ga:gf>0 and ga==0)):
        for arm,color,style in (("usual",control,"--"),("build",primary,"-")):
            games=data["scores"][arm];n=len(games)
            counts=[sum(metric(*score) for score in games[:i])/i for i in range(1,n+1)]
            ax.plot(list(range(1,n+1)),counts,color=color,linestyle=style,linewidth=2.2,alpha=.95)
            ax.scatter(n,counts[-1],s=22,color=color,zorder=3)
        ax.set(title=title,xlim=(1,n+1),ylim=(-.025,1.025),xticks=[1,n//4,n//2,3*n//4,n])
        ax.set_xlabel("Paired fixtures completed",fontsize=10,color=fg)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a7b7bb")
        ax.tick_params(length=0,labelsize=9,colors=fg)
        ax.grid(axis="y",alpha=.2)
    handles=axes[0].get_lines()
    fig.legend(handles,["Current player","Build out at 0–0"],loc="lower center",ncol=2,frameon=False)
    fig.savefig(destination/"hard-fixtures.png",dpi=165,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    if "--plot" in sys.argv:
        plot(json.loads((OUT/"diagnostics.json").read_text()))
    else:
        analyze()
