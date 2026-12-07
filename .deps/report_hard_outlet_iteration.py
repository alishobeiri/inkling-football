"""Collect the independently checked results of the hard-game outlet experiments."""
import numpy as np

from audit_pre_receipt_motion import OUT,SOURCE
from fit_crowded_regain_warning import LEDGER
from match_analysis import score_totals
from match_store import save
from play_crowded_warning import read
from qualify_inkling import file_hash


def differences(pairs):
    def metrics(score):
        gf,ga=score
        return np.array([gf>ga,gf>ga and ga==0,gf,ga],dtype=float)
    deltas=np.stack([metrics(r["early_pass"])-metrics(r["current"]) for r in pairs])
    rng=np.random.default_rng(217105)
    bootstrap=deltas[rng.integers(0,len(pairs),(10000,len(pairs)))].mean(axis=1)
    return {name:dict(per_match=round(float(d),4),paired_95pct=[round(float(x),4) for x in ci])
            for name,d,ci in zip(("wins","clean_wins","goals_for","goals_against"),deltas.mean(axis=0),
                                  np.quantile(bootstrap,[.025,.975],axis=0).T,strict=True)}


def main():
    ground=OUT/"retained-ground-outlet/full-matches"
    bench=LEDGER/"demonstration-reference-hard"
    loft=bench/"on-policy-carriers/forward-loft"
    controller=SOURCE/"player"
    ledger=read(LEDGER/"selection.json")
    profile_hash=file_hash(controller/"features.json")
    assert LEDGER/ledger["player"]==controller and ledger["feature_sha256"]==profile_hash
    series=read(OUT/"hard-match-series.json")
    assert series["sha256"]==profile_hash and series["games"]==260
    crosscheck=read(ground/"independent-check/result.json")
    pairs=read(ground/"screen.json")["pairs"]+crosscheck["pairs"]
    assert len(set(r["seed"] for r in pairs))==len(pairs)==80
    assert all(score_totals([r[k] for r in pairs])==v for k,v in crosscheck["pooled_recent"].items())
    rl=loft/"simulator-return-adapter"
    trained=read(rl/"learning.json");held=read(rl/"held-served.json")
    b=read(bench/"report.json")
    assert len(read(bench/"verified.json"))==20 and b["seeds"]==read(bench/"design.json")["seeds"]
    escape=OUT/"turn-into-space"
    turns={g:read(escape/(g+".json")) for g in ("screen","second") if (escape/(g+".json")).exists()}
    gate=escape/"conditional"
    conditional={g:read(gate/(g+".json")) for g in ("training","second","random") if (gate/(g+".json")).exists()}
    if turns and not turns["screen"]["passed"]:
        assert "training" in conditional
        if conditional["training"]["rule"]:
            assert "second" in conditional
            if conditional["second"]["passed"]:assert "random" in conditional
    assert turns and not all(v["passed"] for v in turns.values()), "Successful escape requires full-match adjudication"
    assert not conditional.get("random",{}).get("passed"), "Successful conditional escape requires full matches"
    clearance=read(escape/"learned-clearance/report.json")
    assert not clearance["passed"], "Calibrated escape needs independent reactive trials"
    assert not held["passed"]
    result=dict(selected_player=ledger["player"],feature_sha256=profile_hash,promoted=False,
        hard_matches=series["totals"],latest_80=crosscheck["pooled_recent"],
        early_pass_difference_per_match=differences(pairs),archive=read(ground/"archived-fixtures/result.json")["pooled"],
        central_passing_rule=read(ground/"terminal-return/report.json"),
        teacher_comparison={k:b[k] for k in ("inkling","reference")},
        transitions=read(bench/"transitions/report.json"),physical_loft_aim=read(bench/"physical-loft-aim/report.json"),
        reinforcement_learning=dict(learning=trained,held={k:v for k,v in held.items() if k!="decisions"}),
        turn_into_space=turns,conditional_escape=conditional,learned_clearance=clearance,
        escape_physics={g:{k:v for k,v in read(escape/(g+"-physical.json")).items() if k!="decisions"} for g in turns},
        chart=str((OUT/"hard-match-series.png").relative_to(LEDGER)),
        replay=str((ground.parent/"early-passing-choice/early-pass-replay.mp4").relative_to(LEDGER)),
        reports=[str(p.relative_to(LEDGER)) for p in (ground/"independent-check/result.json",
                 ground/"terminal-return/report.json",bench/"buildup.json",bench/"transitions/report.json",
                 loft/"coach-comparison/student-second.json",rl/"held-served.json",escape/"screen.json",
                 escape/"learned-clearance/report.json",bench/"physical-loft-aim/report.json")])
    for p in result["reports"]+[result["chart"],result["replay"]]:assert (LEDGER/p).is_file()
    save(OUT/"iteration-results.json",result)
    ledger.update(latest_hard_iteration=str((OUT/"iteration-results.json").relative_to(LEDGER)),
        verified_recent_fixture_series=str((OUT/"hard-match-series.json").relative_to(LEDGER)),
        next_target="Study the timing of the pass request before a defender arrives. On 59 reference high passes with an unambiguous request before contact, the next command repeated high pass 49 times and steered eight times. Fork already chosen forward passes into the existing follow-up and a brief opportunity to maintain the original pass when the receiver remains onside. Measure real kick and next touch, then prospective turnovers and goals. Do not use a teacher action at inference.")
    save(LEDGER/"selection.json",ledger)
    print("Saved results for",len(pairs),"paired recent hard matches and",series["games"],"incumbent fixtures.",flush=True)


if __name__=="__main__":
    main()
