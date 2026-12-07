"""Reconcile fresh passing results with the incumbent series and the three-action return study."""
from collections import Counter
import sys

from confirm_outlet_each_reception import OUT as REPEAT
from fit_crowded_regain_warning import LEDGER
from learn_reception_speed_value import OUT as VALUE
from match_analysis import score_totals
from match_store import save
from play_crowded_warning import read
from play_outlet_each_reception import OUT as PASS
from play_reception_pace import OUT as PACE
from replay_reception_speeds import HORIZON,OUT as BRANCH
from validate_outlet_clean_wins import OUT as VALIDATION
from probe_pending_reception_outlets import OUT as PENDING
from coach_pending_reception_outlets import OUT as COACH
from play_coached_pending_outlets import OUT as COACHED_MATCH
from qualify_inkling import file_hash


def summarize():
    result=read(REPEAT/"decision.json")
    pace=read(PACE/"review.json")
    series=read(PACE/"hard-match-series.json");blocks=series["groups"]
    used={n for b in blocks for n in b["seeds"]}
    validation=read(VALIDATION/"decision.json")
    coached=read(COACHED_MATCH/"decision.json")
    locations=[(REPEAT,"fresh")]+[(VALIDATION,g) for g in ("first","second")]
    for folder in [root/f"{phase}-{batch}"/"current" for root,phase in locations for batch in (1,2)]:
        v=read(folder/"verified-decisions.json")
        seeds=sorted(r["seed"] for r in v if r["verified_decisions"]==3001)
        assert len(seeds)==20 and not used.intersection(seeds)
        used.update(seeds)
        blocks.append(dict(group=len(blocks)+1,source="Fresh passing replication",seeds=seeds,**score_totals([r["score"] for r in v])))
    totals={k:sum(b[k] for b in blocks) for k in series["totals"]}
    assert len(used)==500 and result["fresh_pairs"]==80
    series.update(games=len(used),totals=totals)
    save(REPEAT/"historical-incumbent.json",series)
    learned=read(VALUE/"results.json")
    native={g:read(BRANCH/(g+".json")) for g in ("train","tune","held","replication")}
    n=sum(v["n"] for v in native.values())
    events=read(PASS/"screen-pending-kicks.json")
    requested=sum(v["requests"] for v in events["groups"].values())
    assert requested==read(PASS/"screen.json")["lofts"]
    kicks=read(PASS/"screen-kicks.json")
    assert requested==kicks["value"]["coach_selected_high_pass"]
    assert sum(v.get("high pass",0) for v in events["groups"].values())==kicks["value"]["forward_loft_physically_released"]
    replay=PASS/"confirmation-1/value/match-60078431.mp4"
    assert replay.is_file() and (PACE/"first-touch-replays.mp4").is_file()
    ledger=read(LEDGER/"selection.json")
    if coached["eligible"]:
        profile=COACHED_MATCH/"player"
        ledger.update(prior_player=ledger["player"] if ledger["player"]!=str(profile.relative_to(LEDGER)) else ledger["prior_player"],
                      player=str(profile.relative_to(LEDGER)),feature_sha256=file_hash(profile/"features.json"),
                      selected="Compare actual ground-pass targets during the previous kick's wind-up",
                      paired_report=str((COACHED_MATCH/"decision.json").relative_to(LEDGER)),
                      reason="Met clean-win and scoring criteria against both comparison players on two independent forty-match hard sets.")
    starts=Counter()
    for group in ("screen","confirmation"):
        counts=read(PASS/(group+"-usage.json"));starts.update(counts)
    report=dict(playing_profile=ledger["player"],baseline_games=series["games"],baseline_totals=totals,
        pace=pace["groups"]["screen"],first_touch_value=dict(openings=n,paired_native_steps=n*HORIZON*3,
        raw=native,conditional=learned,rule=read(VALUE/"model.json")),
        passing_full_matches=result,independent_validation=validation,archived_pass_contacts=kicks,pending_kick_by_history=events["groups"],
        pending_pass_comparisons={g:read(PENDING/(g+".json")) for g in ("archive","fresh") if (PENDING/(g+".json")).exists()},
        coached_pending_replays={g:read(COACH/(g+".json")) for g in ("archive","fresh")},
        coached_pending_matches=coached,
        own_half_possession=dict(first_80=read(REPEAT/"turnovers-and-goals.json"),next_80=read(VALIDATION/"turnovers-and-goals.json")),
        passing_use_first_two_groups=starts,full_match=str(replay.relative_to(LEDGER)),
        full_match_score=[2,2],coaching_video_seconds=[89.6,177.3])
    save(REPEAT/"iteration-results.json",report)
    ledger.update(latest_hard_iteration=str((REPEAT/"iteration-results.json").relative_to(LEDGER)),
        historical_incumbent_series=str((REPEAT/"historical-incumbent.json").relative_to(LEDGER)),
        latest_coached_pending_outlets=str((COACHED_MATCH/"decision.json").relative_to(LEDGER)),
        next_target="Compare an aimed outlet at the moment the defender first requests a ground pass, before the kick winds up. Learn which reachable teammate keeps possession using actual next touches and score returns. Preserve the winning profile and compare on disjoint hard fixtures.")
    if not validation["promoted"] and not coached["eligible"]:
        ledger["verified_recent_fixture_series"]=str((REPEAT/"historical-incumbent.json").relative_to(LEDGER))
    save(LEDGER/"selection.json",ledger)
    print("Fresh passing",result["pooled_fresh"],"first touches",n,"selected",result["promoted"],flush=True)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    import numpy as np
    study=read(REPEAT/"decision.json");series=read(REPEAT/"historical-incumbent.json")
    fig,(a,b)=plt.subplots(2,1,figsize=(9.2,6.9),layout="constrained",height_ratios=(1.3,1))
    fig.patch.set_facecolor("#fafaf7")
    colors=("#136477","#ac592c")
    for ax in (a,b):
        ax.set_facecolor("#fafaf7");ax.set_axisbelow(True);ax.grid(axis="y",alpha=.16)
        ax.spines[["left","right","top"]].set_visible(False);ax.tick_params(length=0,labelsize=9)
    x=[20*g["group"] for g in series["groups"]]
    for k,c,label in zip(("wins","clean_wins"),colors,("Wins","Wins without conceding")):
        a.plot(x,[g[k]/20 for g in series["groups"]],lw=2.1,marker="o",ms=4,color=c,label=label)
    a.set_title("Original Inkling policy on hard opponents",loc="left",fontweight="bold",fontsize=15)
    a.set_ylim(0,1.08);a.set_yticks([0,.25,.5,.75,1]);a.yaxis.set_major_formatter(PercentFormatter(1,0))
    a.set_xticks(range(20,len(x)*20+1,40));a.set_xlabel("Matches played   ·   Each point covers 20 fixtures")
    a.legend(ncol=2,frameon=False,loc="lower left")
    groups=[study["groups"][k] for k in ("archived","fresh_first","fresh_replication")]
    groups.extend(read(VALIDATION/(g+".json"))["totals"] for g in ("first","second"))
    labels=("Archive","Fresh set 1","Fresh set 2","Validation 1","Validation 2")
    centers=np.arange(len(groups))
    for j,(name,color,arm) in enumerate((("Incumbent","#788b90","current"),("Per-reception outlet","#18796a","value"))):
        xx=centers+(j-.5)*.33;ys=[g[arm]["clean_wins"] for g in groups]
        bars=b.bar(xx,ys,.31,color=color,label=name)
        b.bar_label(bars,padding=2,fontsize=9)
    b.set_title("Wins without conceding in matched 40-game sets",loc="left",fontweight="bold",fontsize=14)
    b.set_ylim(0,40);b.set_yticks([0,10,20,30,40]);b.set_xticks(centers,labels);b.legend(ncol=2,frameon=False,loc="upper left")
    fig.savefig(REPEAT/"hard-match-results.png",dpi=160,bbox_inches="tight");plt.close(fig)


if __name__=="__main__":
    if "--plot" in sys.argv:plot()
    else:summarize()
