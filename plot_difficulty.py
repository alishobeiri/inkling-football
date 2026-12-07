"""Plot the win rate of one frozen policy against each native CPU difficulty."""
import argparse
from math import sqrt
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from summarize_difficulty import summarize


def wilson(wins,n):
    z=1.959963984540054
    p=wins/n
    den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    half=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0,mid-half),min(1,mid+half)


def draw(folder, output):
    rows=summarize(folder)
    fig,ax=plt.subplots(figsize=(8.8,4.4))
    fig.subplots_adjust(left=.175,right=.83,top=.73,bottom=.19)
    fig.text(.055,.90,"Win rate by opponent difficulty",fontweight="bold",fontsize=20,color="#142c35")
    fig.text(.055,.805,"One frozen Inkling 2 Mini policy  ·  20 fresh matches per level",fontsize=11,color="#526b75")
    for i,(r,color) in enumerate(zip(rows,["#28875c","#35738b","#b05c38"])):
        y=2-i;rate=r["win_rate"];lo,hi=wilson(r["wins"],r["games"])
        ax.hlines(y,lo,hi,color=color,lw=2.7,alpha=.65)
        ax.plot([lo,hi],[y,y],"|",ms=9,mew=1.7,color=color)
        ax.scatter(rate,y,s=105,color=color,edgecolors="white",linewidths=1.5,zorder=3)
        ax.text(1.045,y,f"{rate:.0%}  ({r['wins']}/{r['games']})",ha="left",va="center",
                fontsize=11,color="#142c35",fontweight="bold",clip_on=False)
    ax.set_yticks([2,1,0],[f"{r['level'].title()}  {r['setting']:.2f}" for r in rows])
    ax.set_xlim(-.025,1.025);ax.set_ylim(-.55,2.55)
    ax.set_xticks([0,.2,.4,.6,.8,1]);ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.grid(axis="x",color="#e1e8e9",lw=.8);ax.set_axisbelow(True)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.tick_params(length=0,pad=8,labelsize=10,colors="#4d6570")
    fig.text(.055,.054,"Dots show wins divided by all games. Whiskers show approximate 95% Wilson intervals.",fontsize=9,color="#526b75")
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=160,facecolor="white");plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();draw(a.folder,a.output)
