"""Plot distinct verified hard fixtures played with the exact currently selected features."""
from collections import Counter
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from match_analysis import score_totals
from match_store import save
from play_first_touch_context import OUT as PRIOR
from qualify_inkling import file_hash
from test_contact_refresh import LEDGER, OUT


def read(path):return json.loads(path.read_text())


def main(additional=(), destination=OUT):
    current=read(LEDGER/"selection.json")
    sha=current["feature_sha256"];games={};verified_blocks={}
    assert file_hash(LEDGER/current["player"]/"features.json")==sha
    for root in (PRIOR,OUT,OUT/"carrier-only-matches",*additional):
        for verified in root.glob("*/*/verified-decisions.json"):
            p=verified.parent
            if file_hash(p/"features.json")!=sha:continue
            s=read(p/"settings.json");assert s["scenario"]=="11_vs_11_hard_stochastic"
            rows=read(verified);seeds=sorted(r["seed"] for r in rows if r["verified_decisions"]==3001)
            if len(seeds)!=20:raise ValueError(p)
            block=tuple(seeds)
            verified_blocks[block]=min(verified.stat().st_mtime,verified_blocks.get(block,float("inf")))
            for seed,score in zip(seeds,read(p/"summary.json")["scores"],strict=True):
                if seed in games:assert games[seed]==score
                games[seed]=score
    ordered=sorted(verified_blocks,key=lambda block:(min(block)>=1_000_000, min(block) if min(block)<1_000_000 else verified_blocks[block]))
    seeds=list(dict.fromkeys(seed for block in ordered for seed in block))
    assert set(seeds)==games.keys()
    assert len(seeds)>=40 and len(seeds)%20==0
    groups=[score_totals([games[n] for n in seeds[i:i+20]]) for i in range(0,len(seeds),20)]
    scores=score_totals([games[n] for n in seeds]);n=len(seeds)
    save(destination/"selected-hard-results.json",dict(player=current["player"],sha256=sha,games=n,totals=scores,
        groups=[dict(seeds=[seeds[i],seeds[i+19]],**metrics) for i,metrics in zip(range(0,n,20),groups)]))
    x=np.arange(len(groups));c="#087c70";warm="#ad6137";dark="#233c45"
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.8));fig.subplots_adjust(left=.075,right=.97,top=.69,bottom=.21,wspace=.31)
    fig.text(.075,.91,"Inkling on hard opponents",fontsize=23,fontweight="bold",color=dark)
    fig.text(.075,.826,f"{n} distinct full matches with the selected context. Each group contains 20 fixtures.",fontsize=11,color="#475b64")
    clean=[s["clean_wins"] for s in groups];win=[s["wins"] for s in groups]
    a.bar(x,clean,.65,color=c,label="Clean wins")
    a.bar(x,np.subtract(win,clean),.65,bottom=clean,color="#a9c7cd",label="Other wins")
    a.set(ylim=(0,21),yticks=[0,5,10,15,20],title="Wins per 20 matches")
    for i,count in enumerate(win):a.text(i,count+.18,str(count),ha="center",fontsize=8,color=dark)
    b.plot(x,[s["goals_for"] for s in groups],color=c,marker="o",lw=2,label="Scored")
    b.plot(x,[s["goals_against"] for s in groups],color=warm,marker="o",lw=2,label="Conceded")
    b.set_ylim(0);b.set_title("Goals per 20 matches")
    for ax in (a,b):
        ax.set_xticks(x,[str(i+1) for i in x]);ax.set_xlabel("Fixture group")
        ax.set_axisbelow(True);ax.grid(axis="y",alpha=.16);ax.tick_params(length=0,labelcolor="#4a6068")
        for spine in ("top","right","left"):ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#a9b9be")
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.22),ncol=2,frameon=False,fontsize=9)
    fig.savefig(destination/"selected-hard-results.png",dpi=150,bbox_inches="tight");plt.close(fig)
    print(n,scores,flush=True)


if __name__=="__main__":main()
