"""Reconcile terminal pass rollouts, independently served decisions and full hard matches."""
from audit_pre_receipt_motion import SOURCE
from benchmark_reference_hard import OUT as BENCH
from coach_from_final_pass_returns import OUT as COACH
from finish_forward_pass_returns import OUT as ROLLS
from fit_crowded_regain_warning import LEDGER
from learn_forward_loft import OUT as LOFT
from match_analysis import score_totals
from match_store import save
from play_coached_full_time_outlets import OUT as COACHED_MATCH
from play_crowded_warning import read
from play_two_goal_outlet_guard import OUT as GUARD
from probe_penalty_area_pass import OUT as BOX
from qualify_full_time_pass_value import OUT as MATCH
from qualify_inkling import file_hash
from review_current_hard_goals import cases
from report_hard_outlet_iteration import differences
from test_hard_pass_commitment import OUT as COMMIT


def verified_totals(study):
    report=read(study/"screen.json")
    for s in ("current","value"):
        assert report["totals"][s]==score_totals([r[s] for r in report["pairs"]])
    assert len({r["seed"] for r in report["pairs"]})==40
    return {k:v for k,v in report.items() if k!="pairs"}


def plot_full_matches():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    variants=[("current","#698089","Current player"),("coached","#08796c","Coached passing")]
    include_guard=(GUARD/"decision.json").is_file()
    if include_guard:variants.append(("guarded","#b7652e","Protect a two-goal lead"))
    cohorts=[]
    for stage,label in (("screen","First 40 matches"),("confirmation","Second 40 matches")):
        p=COACHED_MATCH/(stage+".json")
        if not p.exists():continue
        data=read(p)["totals"]
        arms=dict(current=data["current"],coached=data["value"])
        if include_guard:arms["guarded"]=read(GUARD/(stage+".json"))["totals"]["value"]
        cohorts.append((label,arms))
    fig,axes=plt.subplots(2,2,figsize=(9.2,6.6))
    fig.subplots_adjust(left=.07,right=.97,bottom=.09,top=.82,wspace=.20,hspace=.45)
    fig.suptitle("Hard matches with the revised passing instructions",fontsize=17,fontweight="bold",y=.97)
    for ax,(key,title) in zip(axes.flat,(("wins","Wins"),("clean_wins","Wins without conceding"),
                                        ("goals_for","Goals scored"),("goals_against","Goals conceded")),strict=True):
        x=np.arange(len(cohorts))
        for j,(arm,color,label) in enumerate(variants):
            offset=(j-(len(variants)-1)/2)*.25
            bars=ax.bar(x+offset,[data[arm][key] for _,data in cohorts],.23,color=color,label=label)
            ax.bar_label(bars,padding=2,fontsize=9)
        ax.set_xticks(x,[label for label,_ in cohorts],fontsize=9)
        limit=42 if key in ("wins","clean_wins") else max(data[k][key] for _,data in cohorts for k,_,_ in variants)*1.2
        ax.set_ylim(0,limit);ax.set_title(title,loc="left",fontsize=12)
        ax.spines[["top","right","left"]].set_visible(False);ax.tick_params(length=0);ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.16)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.925),ncol=len(variants),frameon=False,fontsize=10)
    dest=ROLLS/"paired-hard-results.png";fig.savefig(dest,dpi=155);plt.close(fig)


def main():
    numeric=read(MATCH/"decision.json");coach=read(COACHED_MATCH/"decision.json")
    numerical=verified_totals(MATCH);coached=verified_totals(COACHED_MATCH)
    assert numerical["totals"]["current"]==coached["totals"]["current"]
    paired=[dict(current=r["current"],early_pass=r["value"],seed=r["seed"])
            for stage in coach["results"] for r in read(COACHED_MATCH/(stage+".json"))["pairs"]]
    assert len({r["seed"] for r in paired})==len(paired)
    chosen=read(LEDGER/"selection.json")
    base=SOURCE/"player"
    if coach["qualified"] and not numeric["promoted"]:
        player=COACHED_MATCH/"player"
        assert LEDGER/chosen["player"] in (base,player)
        chosen.update(player=str(player.relative_to(LEDGER)),prior_player=str(base.relative_to(LEDGER)),
                      feature_sha256=file_hash(player/"features.json"),selected="Full-match coaching on the forward outlet",
                      reason="The coaches' passing prompt met win, net-goal and clean-sheet criteria in two independent sets of forty hard matches.",
                      paired_report=str((COACHED_MATCH/"decision.json").relative_to(LEDGER)))
    elif coach["qualified"] and numeric["promoted"]:
        assert (ROLLS/"head-to-head/decision.json").exists(), "Both variants qualified; compare them on fresh seeds"
    assert chosen["feature_sha256"]==file_hash(LEDGER/chosen["player"]/"features.json")
    splits={g:read(ROLLS/(g+".json")) for g in ("screen","first","second","random")}
    branch_count=sum(v["cases"] for v in splits.values());ticks=sum(v["verified_ticks"] for v in splits.values())
    direct=read(ROLLS/"match-value/report.json")
    smooth=read(ROLLS/"smoothed-match-value/report.json")
    prefs=ROLLS/"paired-preference-adapter"
    training=read(prefs/"learning.json");three=LOFT/"pass-length-comparison/learned-ranking"
    token_rank=read(prefs/"calibrated-token-ranking/report.json")
    protection=read(GUARD/"decision.json")
    if protection["eligible_for_new_matches"]:
        assert (GUARD/"fresh/decision.json").exists(), "The lead protection rule earned fresh full matches"
    if all(r["passed"] for r in token_rank.values()):
        assert (ROLLS/"token-ranking-matches/decision.json").exists(), "The calibrated decoder earned full matches"
    methods={}
    for group in ("held","replication"):
        adapter=read(prefs/(group+".json"))
        methods[group]=dict(terminal=direct[group],smoothed=smooth[group],
                            coached=read(COACH/(group+".json")),
                            preference_adapter={k:v for k,v in adapter.items() if k!="replies"},
                            three_controls=read(three/(group+".json")))
    for key in ("preference_adapter","three_controls"):
        if all(methods[g][key]["passed"] for g in methods):
            assert (ROLLS/(key+"-matches")/"decision.json").exists(), f"{key} earned a full-match trial"
    box={"screen":read(BOX/"screen.json")}
    if box["screen"]["passed"]:
        box["second"]=read(BOX/"second.json")
        if box["second"]["passed"]:assert (BOX/"full-matches/decision.json").exists(), "Passing into the box earned full matches"
    prior=read(BENCH/"first-concession-by-lead.json");latest=read(MATCH/"baseline-first-concessions.json")
    own=sum(r["origin"]=="own_half_turnover" for r in prior["first_concessions"]+latest["first_concessions"])
    first=len(prior["first_concessions"])+len(latest["first_concessions"])
    chart=read(MATCH/"hard-match-series.json")
    assert chart["games"] in (300,340,380) and (MATCH/"hard-match-series.png").is_file()
    extra=[]
    for study in (COACHED_MATCH,MATCH):
        for folder in sorted(study.glob("confirmation-*/current")):
            for rec in read(folder/"verified-decisions.json"):
                score,events=cases(folder/f"match-{rec['seed']}.json");assert score==rec["score"]
                extra.extend(e for e in events if e["first"])
    own+=sum(e["origin"]=="own_half_turnover" for e in extra);first+=len(extra)
    assert first==chart["games"]-chart["totals"]["clean_sheets"]
    result=dict(incumbent=str(base.relative_to(LEDGER)),selected_player=chosen["player"],
        incumbent_series=chart["totals"],incumbent_games=chart["games"],
        incumbent_first_concessions=dict(own_half_turnover=own,total=first),
        rollouts=dict(cases=branch_count,verified_alternative_ticks=ticks,cohorts=splits),
        numeric_full_matches=numerical,coached_full_matches=coached,numeric_selection=numeric,
        coached_selection=coach,selected_forecast=read(MATCH/"choice.json")["selected"],
        coached_pooled={k:score_totals([r[a] for r in paired]) for k,a in (("current","current"),("coached","early_pass"))},
        coached_paired_uncertainty=differences(paired),
        held_out_estimates=methods,preference_training=training,attacking_outlet=box,
        reference_chance_creation=read(BENCH/"shot-creation/report.json"),
        pass_timing=read(BENCH/"pass-request-timing/report.json"),
        straight_after_pass=read(COMMIT/"screen.json"),physical_contacts=read(COMMIT/"physical-screen.json"),
        chart=str((MATCH/"hard-match-series.png").relative_to(LEDGER)),
        replay=str((COMMIT/"same-target-replay.mp4").relative_to(LEDGER)),
        match_replays=read(COACHED_MATCH/"replays.json"),
        two_goal_full_matches=protection,calibrated_token_ranking=token_rank,
        two_goal_replay=str((GUARD/"two-goal-lead-replay.mp4").relative_to(LEDGER)),
        protective_carry={g:read(COACH/"protecting-two-goals"/(g+".json")) for g in ("held","replication")})
    save(ROLLS/"iteration-results.json",result)
    chosen.update(latest_hard_iteration=str((ROLLS/"iteration-results.json").relative_to(LEDGER)),
                  verified_recent_fixture_series=str((MATCH/"hard-match-series.json").relative_to(LEDGER)),
                  next_target=("Measure which possession losses from a controlled first touch can be prevented before the challenger arrives. "
                               f"In {chart['games']} baseline fixtures {own} of {first} first concessions followed own-half turnovers. "
                               "Use native kicks, touches and real subsequent goals to compare the pass and carry."))
    save(LEDGER/"selection.json",chosen)
    print("Terminal case count and simulator ticks",branch_count,ticks,"selected",chosen["selected"],flush=True)


if __name__=="__main__":main()
