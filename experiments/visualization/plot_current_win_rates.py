"""Show the medium qualification history and the two newest hard cohorts for the passing player."""
from datetime import datetime
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as dates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from plot_win_rate import TZ,point

LADDER=ROOT/"runs/staged-reliability"
BENCH=ROOT/"runs/difficulty-benchmark/current-passing"
DEV=ROOT/"runs/hard-development/box-edge"
OUT=ROOT/"runs/charts/win-rate-medium-and-hard.png"
BLUE="#195c83"
TEAL="#298276"
RED="#a84d36"
INK="#182f3c"
MUTED="#4e6371"


def rate(scores):
    assert len(scores)==20
    return (sum(a>b for a,b in scores)/20, sum(a>0 and b==0 for a,b in scores)/20)


def main():
    history=[]
    for path in sorted((LADDER/"medium").glob("*/result.json")):
        design=json.loads((path.parent/"frozen.json").read_text())
        scores=json.loads(path.read_text())["scores"]
        p=point(path.parent,design["seeds"],"Medium")
        wins,clean=rate(scores)
        assert p and p["win_rate"]==wins and p["clean_wins"]==round(clean*20)
        history.append((datetime.fromisoformat(p["completed"]),wins,clean))
    history.sort()
    first=json.loads((BENCH/"comparison.json").read_text())
    later=json.loads((DEV/"development.json").read_text())["results"]
    earlier_scores=[r["hard"] for r in first["by_seed"].values()]
    second_seeds=json.loads((DEV/"design.json").read_text())["seed_groups"]["development"]["hard"]
    assert len(second_seeds)==20 and set(map(int,first["by_seed"])).isdisjoint(second_seeds)
    earlier,second=rate(earlier_scores),rate(later["usual"]["hard"]["scores"])
    trial=rate(later["early"]["hard"]["scores"])[0]
    fig,(timeline,hard)=plt.subplots(1,2,figsize=(12.4,5.25),gridspec_kw={"width_ratios":[2.45,1]})
    fig.subplots_adjust(left=.07,right=.95,top=.74,bottom=.20,wspace=.28)
    fig.text(.065,.943,"Inkling’s win rate over time",fontsize=23,weight="bold",color=INK)
    fig.text(.066,.871,"Full 11v11 matches  ·  Each point represents 20 games  ·  Draws count in the denominator",
             fontsize=11,color=MUTED)
    for ax in (timeline,hard):
        ax.set_ylim(0,1.08)
        ax.set_yticks([0,.25,.5,.75,1])
        ax.yaxis.set_major_formatter(PercentFormatter(1,0))
        ax.grid(axis="y",color="#dae3e7",lw=.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelsize=9.5,colors=MUTED,pad=6)
    ts=[p[0] for p in history]
    for i,label,color,marker in [(1,"All wins",BLUE,"o"),(2,"Wins without conceding",TEAL,"s")]:
        timeline.plot(ts,[p[i] for p in history],lw=1.45,marker=marker,ms=3.9,color=color,label=label)
        hard.plot([0,1],[earlier[i-1],second[i-1]],color=color,lw=1.65,marker=marker,ms=6)
        for x,v in enumerate([earlier[i-1],second[i-1]]):
            hard.annotate(f"{v:.0%}",(x,v),xytext=(0,9 if i==1 else -16),textcoords="offset points",
                          ha="center",color=color,weight="bold",fontsize=10)
    timeline.set_title(f"Medium  ·  {len(history)} frozen-policy tests",loc="left",fontsize=13,color=INK,weight="bold",pad=10)
    timeline.xaxis.set_major_locator(dates.HourLocator(byhour=[0,6,12,18],tz=TZ))
    timeline.xaxis.set_major_formatter(dates.DateFormatter("%b %d\n%H:%M",tz=TZ))
    timeline.margins(x=.03)
    hard.set_title("Hard  ·  Current passing player",loc="left",fontsize=13,color=INK,weight="bold",pad=10)
    hard.set_xlim(-.3,1.4)
    hard.set_xticks([0,1],["First 20","Next 20"])
    hard.scatter([1],[trial],s=65,marker="x",linewidth=1.8,color=RED,zorder=5)
    hard.annotate(f"Early-shot trial {trial:.0%}",(1,trial),xytext=(-8,14),ha="right",
                  textcoords="offset points",fontsize=9,color=RED)
    timeline.legend(loc="lower center",bbox_to_anchor=(.49,-.34),ncol=2,frameon=False,
                    handlelength=2.4,columnspacing=2.2,fontsize=10)
    fig.text(.72,.094,"Same player, two distinct seed sets.",color=MUTED,fontsize=9.5)
    fig.text(.72,.048,"The trial reused the second set.",color=MUTED,fontsize=9.5)
    fig.savefig(OUT,dpi=175,facecolor="white")
    plt.close(fig)
    print(len(history),earlier,second,trial,OUT)


if __name__=="__main__":main()
