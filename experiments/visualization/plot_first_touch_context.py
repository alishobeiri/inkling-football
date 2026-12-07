"""Show cumulative verified full-match win and clean-win rates in fixture order."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from play_first_touch_context import GROUPS,CONFIRM,OUT

COLORS={"usual":"#697885","geometry":"#96733d","coached":"#007d71"}
NAMES={"usual":"Current player at start","geometry":"Contact geometry","coached":"Geometry + coaching"}


def main():
    selection=json.loads((OUT/"screen.json").read_text())["selected"]
    confirmed=(OUT/"confirmation.json").exists()
    modes=["usual",selection] if confirmed else list(COLORS)
    data={m:[] for m in modes}
    cohorts={**GROUPS,**CONFIRM} if confirmed else GROUPS
    for g,ss in cohorts.items():
        for m in modes:
            folder=OUT/g/m
            assert {e["seed"] for e in json.loads((folder/"verified-decisions.json").read_text())}==set(ss)
            data[m].extend(json.loads((folder/"summary.json").read_text())["scores"])
    n=len(data["usual"])
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.9))
    fig.subplots_adjust(left=.085,right=.975,top=.70,bottom=.23,wspace=.26)
    fig.text(.085,.92,"First-touch tactics on hard",fontsize=22,weight="bold",color="#233941")
    fig.text(.085,.835,f"{n} paired fixtures per player. Each point includes all completed fixtures through that seed.",
             fontsize=10.5,color="#4e6570")
    for ax,metric,title in zip(axes,(lambda gf,ga:gf>ga,lambda gf,ga:gf>0 and ga==0),("Win rate","Clean-win rate")):
        for m,results in data.items():
            count=0;ys=[]
            for i,r in enumerate(results,1):
                count+=metric(*r);ys.append(count/i)
            ax.plot(range(1,n+1),ys,color=COLORS[m],linestyle="--" if m=="usual" else "-",label=NAMES[m],lw=2)
            ax.scatter(n,ys[-1],color=COLORS[m],s=16)
        ax.set(xlim=(1,n+1),ylim=(-.025,1.03),xticks=[1,n//4,n//2,3*n//4,n])
        ax.set_title(title,loc="left",fontweight="bold",fontsize=12,color="#233941")
        if confirmed:ax.axvline(40.5,ls=":",color="#bcc7ca",lw=.8)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[["top","right","left"]].set_visible(False);ax.spines["bottom"].set_color("#b7c2c5")
        ax.tick_params(length=0,labelsize=9,colors="#546671");ax.grid(axis="y",alpha=.2)
        ax.set_xlabel("Paired fixtures completed",fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=len(modes),loc="lower center",frameon=False)
    fig.savefig(OUT/"hard-first-touch-results.png",dpi=160,bbox_inches="tight");plt.close(fig)


if __name__=="__main__":main()
