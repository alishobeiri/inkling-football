"""Plot empirical goal risk after non-shot giveaways with full-match uncertainty intervals."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"runs/tinker-imitation/concession-risk/circulation/own-half-loss-prevention/aim-through-pass/kick-duration"


if __name__=="__main__":
    q=json.loads((DATA/"turnover-cost-validation.json").read_text())
    games=q["predictions"]
    groups=[("non-shot in own half with limited cover","Our half · 0–1 behind","#ab4d2e"),
            ("non-shot in own half with support","Our half · 2+ behind","#237766"),
            ("non-shot in opposing half","Their half","#476979")]
    fig,ax=plt.subplots(figsize=(8.5,3.7),dpi=160)
    fig.subplots_adjust(left=.285,right=.79,bottom=.22,top=.75)
    ix=np.random.default_rng(106).integers(0,len(games),(4000,len(games)))
    for i,(key,label,color) in enumerate(groups):
        n,y=q["groups"][key]
        observations=np.asarray([g["counts"][key] for g in games])
        boot=observations[ix].sum(1)
        lo,hi=np.quantile(100*boot[:,1]/boot[:,0],[.025,.975])
        rate=100*y/n
        ax.errorbar(rate,i,xerr=[[rate-lo],[hi-rate]],fmt="o",color=color,elinewidth=2,
                    markersize=8,capsize=4,zorder=3)
        ax.text(1.03,i,f"{rate:.2f}%   ({y}/{n:,})",transform=ax.get_yaxis_transform(),
                ha="left",va="center",fontsize=10,color="#213842")
    ax.set(yticks=range(3),yticklabels=[g[1] for g in groups],ylim=(2.45,-.45),xlim=(0,6.1))
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.grid(axis="x",color="#dce3e3",lw=.8)
    ax.tick_params(length=0,pad=6,labelcolor="#2e4650")
    ax.spines[:].set_visible(False)
    fig.text(.035,.92,"When does a giveaway turn into a goal?",fontsize=18,weight="bold",color="#1c3541")
    fig.text(.035,.83,"Probability the opponent scores on their ensuing possession · 204 medium matches",
             fontsize=10.5,color="#435863")
    fig.text(.035,.077,"Cover counts outfield teammates closer to our goal at our last controlled touch.",
             fontsize=9,color="#435863")
    fig.text(.035,.026,"Shot requests are tracked separately. Intervals resample full matches (95%).",
             fontsize=9,color="#435863")
    fig.savefig(ROOT/"runs/charts/possession-loss-goal-risk.png",facecolor="white")
    plt.close(fig)
