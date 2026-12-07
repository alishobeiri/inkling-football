"""Reconcile original fixtures, recovery branches and the live-match comparisons."""
import sys

from coach_defensive_examples import OUT as COACH
from estimate_hard_recovery_value import OUT as VALUE
from fit_crowded_regain_warning import LEDGER
from learn_hard_defensive_examples import OUT
from match_analysis import score_totals
from match_store import save
from play_crowded_warning import read
from play_hard_defensive_examples import OUT as MATCH
from probe_first_ground_pass_aim import OUT as PRIOR
from replicate_hard_recovery import OUT as VALIDATION
from label_hard_recovery_counterfactuals import OUT as SHADOW
from learn_loose_ball_after_recovery import OUT as LOOSE
from test_clean_sheet_recovery import OUT as GUARDED
from confirm_hard_recovery_final import OUT as FINAL


def first_goals(stage):
    result={}
    for arm,values in stage.items():
        report={k:v for k,v in values.items() if k!="traces"}
        confirmed=[t for t in values["traces"] if t["turnover"]]
        report["opponent_control_at_least_2s_after_our_last_control"]=sum(
            t["turnover"]["opponent_tick"]-t["origin"]["tick"]>=20 for t in confirmed)
        result[arm]=report
    return result


def series_and_totals():
    series=read(PRIOR/"historical-incumbent.json")
    assert series["games"]==540
    seeds={n for b in series["groups"] for n in b["seeds"]}
    assert len(seeds)==540
    matches=read(MATCH/"decision.json")
    totals=matches["results"]
    stages=[(MATCH,g) for g in sorted({stage for v in totals.values() for stage in v})]
    for name,g in (("replication A","first"),("replication B","second")):
        stages.append((VALIDATION,g))
        totals["factual"][name]=read(VALIDATION/(g+"-factual.json"))["totals"]
    if (GUARDED/"prospective.json").is_file():
        stages.extend([(GUARDED,"new-a"),(GUARDED,"new-b")])
    if (FINAL/"decision.json").is_file() and read(FINAL/"decision.json")["tested"]:
        for name,stage in (("final A","new-a"),("final B","new-b")):
            stages.append((FINAL,stage))
            totals["factual"][name]=read(FINAL/(stage+"-factual.json"))["totals"]
    for root,stage in stages:
        for j in (1,2):
            batch=read(root/f"{stage}-{j}/current/verified-decisions.json")
            ns={r["seed"] for r in batch if r["verified_decisions"]==3001}
            assert len(ns)==20 and not ns.intersection(seeds)
            seeds.update(ns)
            series["groups"].append(dict(group=len(series["groups"])+1,seeds=sorted(ns),
                source="New hard defensive comparison",**score_totals([r["score"] for r in batch])))
    series["games"]=len(seeds)
    series["totals"]={k:sum(b[k] for b in series["groups"]) for k in series["totals"]}
    return series,totals


def main():
    series,totals=series_and_totals()
    save(OUT/"original-player-series.json",series)
    matches=read(MATCH/"decision.json")
    validation=read(VALIDATION/"decision.json")
    guarded=read(GUARDED/"decision.json")
    last=read(FINAL/"decision.json")
    ledger=read(LEDGER/"selection.json")
    report=dict(playing_profile=ledger["player"],original_games=series["games"],original_totals=series["totals"],
        coverage=read(OUT/"coverage.json"),replays=read(OUT/"replay-results.json"),coaches=read(COACH/"decision.json"),
        learned_action_values=read(VALUE/"decision.json"),secured=read(OUT/"secured-recoveries.json"),
        matches=matches,independent_validation=validation,score_dependent_defense=guarded,
        final_independent_confirmation=last,same_position_teacher=read(SHADOW/"report.json"),
        movement_student=read(SHADOW/"student/report.json"),match_totals=totals,
        match_play_first_40=read(OUT/"match-play-original.json"),
        first_concessions={stage:first_goals(arms) for stage,arms in read(OUT/"first-concession-risk.json").items()},
        first_goal_by_score=read(OUT/"first-goal-by-score.json"),
        loose_ball_forecast=read(LOOSE/"forecast.json"),loose_ball_replays=read(LOOSE/"replay-results.json"),
        isolated_returns=read(OUT/"isolated-full-time-returns/results.json"),
        final_score_action_ranking=read(OUT/"isolated-full-time-returns/action-ranking/results.json"),
        video=read(OUT/"video.json"),saved_goal_video=read(OUT/"saved-goal-video.json"),
        full_match_video=read(OUT/"full-match-video.json"))
    save(OUT/"iteration-results.json",report)
    exposure=report["first_goal_by_score"]
    def lead_pattern(stage):
        a,b=stage["current"],stage["factual"]
        return (b["ahead_first_goals_per_90_minutes_at_risk"] < a["ahead_first_goals_per_90_minutes_at_risk"] and
                b["level_first_goals_per_90_minutes_at_risk"] >= a["level_first_goals_per_90_minutes_at_risk"])
    if "final" in exposure and all(lead_pattern(s) for s in exposure.values()):
        target="Test activation only while leading on fresh hard seeds. In both separate studies the recovery context lowered the first-concession rate when ahead, while its 0–0 rate rose or stayed level."
    else:
        target="Compare the original own-half pass with a supporting outlet before release when the projected flight leaves the ball loose for two seconds. Verify who makes the next touch and the full-time score."
    ledger.update(latest_hard_iteration=str((OUT/"iteration-results.json").relative_to(LEDGER)),
        historical_incumbent_series=str((OUT/"original-player-series.json").relative_to(LEDGER)),
        next_target=target)
    if not matches["selected"] and not validation["promoted"] and not guarded["promoted"] and not last.get("promoted"):
        ledger["verified_recent_fixture_series"]=ledger["historical_incumbent_series"]
    save(LEDGER/"selection.json",ledger)
    print(series["games"],series["totals"],totals,flush=True)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    import numpy as np
    series,totals=series_and_totals()
    fig=plt.figure(figsize=(10.6,7.0),layout="constrained")
    grid=fig.add_gridspec(3,4,height_ratios=(2.1,.25,1.2))
    a=fig.add_subplot(grid[0,:])
    title=fig.add_subplot(grid[1,:])
    title.axis("off")
    lower=[fig.add_subplot(grid[2,j]) for j in range(4)]
    fig.patch.set_facecolor("#fafaf8")
    for ax in (a,*lower):
        ax.set_facecolor("#fafaf8");ax.spines[["left","right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.16);ax.set_axisbelow(True);ax.tick_params(length=0,labelsize=9)
    xs=[20*g["group"] for g in series["groups"]]
    for k,label,color in (("wins","Wins","#156779"),("clean_wins","Wins without conceding","#ad5c34")):
        a.plot(xs,[g[k]/20 for g in series["groups"]],marker="o",ms=3.5,lw=1.8,color=color,label=label)
    a.set_ylim(0,1.07);a.set_yticks([0,.25,.5,.75,1]);a.yaxis.set_major_formatter(PercentFormatter(1,0))
    a.set_xticks(sorted(set([*range(20,xs[-1]-20,60),xs[-1]])));a.set_xlabel("Hard matches played · Each point covers 20 fixtures")
    a.legend(frameon=False,ncol=2,loc="lower left");a.set_title("Original Inkling player on hard opponents",loc="left",fontweight="bold",fontsize=15)
    study=totals["factual"]
    stages=["first","replication A","replication B"]
    labels=["Initial","Test A","Test B"]
    if "final A" in study:
        stages.extend(["final A","final B"])
        labels=["Initial","A","B","C","D"]
    x=np.arange(len(stages))
    for ax,(key,label) in zip(lower,(("wins","Wins"),("clean_wins","Clean wins"),
                                     ("goals_for","Goals scored"),("goals_against","Goals conceded"))):
        for arm,name,color,offset in (("current","Original","#78898d",-.20),
                                      ("candidate","Recovery examples","#117765",.20)):
            counts=[study[g][arm][key] for g in stages]
            bars=ax.bar(x+offset,counts,width=.38,color=color,label=name)
            ax.bar_label(bars,padding=2,fontsize=8 if len(stages)>3 else 9,
                         rotation=45 if len(stages)>3 and key=="goals_for" else 0)
        ax.set_xticks(x,labels)
        ax.set_ylim(0,40 if key in ("wins","clean_wins") else max(study[g][k][key] for g in stages for k in ("current","candidate"))*1.23)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4,integer=True))
        ax.set_title(label,fontsize=11,loc="left")
    title.text(0,.5,"Paired hard matches · 40 fixtures per set",va="center",weight="bold",fontsize=13)
    title.legend(*lower[0].get_legend_handles_labels(),loc="center right",ncol=2,frameon=False)
    fig.savefig(OUT/"hard-match-results.png",dpi=155,bbox_inches="tight");plt.close(fig)


if __name__=="__main__":
    plot() if "--plot" in sys.argv else main()
