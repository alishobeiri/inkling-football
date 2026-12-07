"""Reconcile the new hard fixtures, pass contacts and match evidence for the playing profile."""
import sys

from fit_crowded_regain_warning import LEDGER
from confirm_outlet_each_reception import OUT as PRIOR
from match_analysis import score_totals
from match_store import save
from play_crowded_warning import read
from play_first_ground_pass_aim import OUT as MATCH
from probe_first_ground_pass_aim import OUT


def report():
    series=read(PRIOR/"historical-incumbent.json")
    assert series["games"] == 500
    ledger=read(LEDGER/"selection.json")
    matches=read(MATCH/"decision.json")
    original={n for block in series["groups"] for n in block["seeds"]}
    assert len(original)==500
    for stage in matches["results"]:
        for block in (1,2):
            folder=MATCH/f"{stage}-{block}"/"current"
            verified=read(folder/"verified-decisions.json")
            seeds=sorted(r["seed"] for r in verified if r["verified_decisions"]==3001)
            assert len(seeds)==20 and not original.intersection(seeds)
            original.update(seeds)
            series["groups"].append(dict(group=len(series["groups"])+1,source="Fresh first-pass aim comparison",
                seeds=seeds,**score_totals([r["score"] for r in verified])))
    series["games"]=len(original)
    series["totals"]={k:sum(b[k] for b in series["groups"]) for k in series["totals"]}
    save(OUT/"historical-incumbent.json",series)
    physical={g:read(OUT/f"actual-passes-{g}.json") for g in ("screen","second")}
    branches=read(OUT/"decision.json")
    forecast=read(OUT/"target-forecast.json")
    ranked=read(OUT/"ranked-destinations/decision.json")
    video=read(OUT/"replay-examples.json")
    assert (OUT/"turn-before-passing.mp4").is_file() and sum(x["turns"] for x in physical.values())==35
    result=dict(baseline_games=series["games"],baseline_totals=series["totals"],playing_profile=ledger["player"],
        full_matches=matches,matched_openings=branches,actual_passes=physical,forecasts=forecast["groups"],
        two_receiver_replays=ranked,learned_turn_value=read(OUT/"learned-turn-value/decision.json"),
        short_replay=video,earlier_160=read(PRIOR/"iteration-results.json")["independent_validation"]["all_fresh_160"])
    save(OUT/"iteration-results.json",result)
    ledger.update(latest_hard_iteration=str((OUT/"iteration-results.json").relative_to(LEDGER)),
        historical_incumbent_series=str((OUT/"historical-incumbent.json").relative_to(LEDGER)))
    if not matches["promoted"]:
        ledger["verified_recent_fixture_series"]=ledger["historical_incumbent_series"]
    ledger["next_target"]=("Distinguish a requested short pass from the physical kick, and measure the time to release and whether the intended receiver "
        "gets the ball before a challenger. The close-range 3D examples and ranked destination outcomes are in the latest hard iteration.")
    save(LEDGER/"selection.json",ledger)
    print(series["games"],series["totals"],matches,flush=True)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    import numpy as np
    series=read(OUT/"historical-incumbent.json")
    results=read(OUT/"iteration-results.json")
    fig,(ax,comp)=plt.subplots(2,1,figsize=(9.5,6.4),height_ratios=(1.55,1),layout="constrained")
    fig.patch.set_facecolor("#fafaf8")
    for a in (ax,comp):
        a.set_facecolor("#fafaf8")
        a.spines[["left","right","top"]].set_visible(False)
        a.grid(axis="y",alpha=.17)
        a.set_axisbelow(True)
        a.tick_params(length=0)
    x=[20*g["group"] for g in series["groups"]]
    for key,label,color in (("wins","Wins","#156b79"),("clean_wins","Wins without conceding","#a4542a")):
        ax.plot(x,[g[key]/20 for g in series["groups"]],marker="o",ms=4,lw=1.9,color=color,label=label)
    ax.set_ylim(0,1.08)
    ax.set_yticks([0,.25,.5,.75,1])
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.set_xticks(list(range(20,x[-1],60))+[x[-1]])
    ax.set_xlabel("Hard matches played · Each point covers 20 fixtures")
    ax.legend(frameon=False,ncol=2,loc="lower left")
    ax.set_title("Inkling’s current benchmark on hard opponents",loc="left",fontweight="bold",fontsize=15)
    data=results["full_matches"]["results"]
    names=list(data)
    modes=(("current","Original player","#78898d"),("turn","Turn before passing","#167967"))
    y=np.arange(2*len(names))
    labels=[]
    for i,stage in enumerate(names):
        suffix="" if len(names)==1 else f" · set {i+1}"
        labels.extend(["Wins"+suffix,"Wins without conceding"+suffix])
    for i,(key,name,color) in enumerate(modes):
        vals=[data[g][key][metric] for g in names for metric in ("wins","clean_wins")]
        bars=comp.bar(y+(.36*(i-.5)),vals,.33,label=name,color=color)
        comp.bar_label(bars,padding=2,fontsize=10)
    comp.set_xticks(y,labels)
    comp.set_ylim(0,46)
    comp.set_yticks([0,10,20,30,40])
    comp.legend(frameon=False,ncol=2,loc="upper right")
    comp.set_title("Immediate pass or a safer turn? 40 hard games per set",loc="left",fontweight="bold",fontsize=13)
    fig.savefig(OUT/"hard-match-results.png",dpi=160,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    plot() if "--plot" in sys.argv else report()
