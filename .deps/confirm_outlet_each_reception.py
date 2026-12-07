"""Evaluate the frozen per-reception passing prompt on an additional untouched forty."""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic,sleep

from audit_pre_receipt_motion import SOURCE
from compare_clean_defenses import frozen_json
from fit_crowded_regain_warning import LEDGER
from match_analysis import score_totals
from match_store import save
from play_crowded_warning import read
from play_outlet_each_reception import OUT as STUDY
from play_reception_pace import OUT as PACE
from qualify_full_time_pass_value import compare,play
from qualify_inkling import ROOT,file_hash
from report_hard_outlet_iteration import differences

OUT=STUDY/"fresh-replication"


def main():
    OUT.mkdir(exist_ok=True)
    base=SOURCE/"player";candidate=STUDY/"player"
    groups=read(PACE/"design.json")["groups"]["confirmation"]
    name="fresh"
    design=OUT/"design.json"
    if not design.exists():
        seeds=set(sum(groups,[]))
        assert len(seeds)==40 and not seeds.intersection(sum(read(STUDY/"design.json")["cohorts"]["confirmation"],[]))
        known={int(p.stem[6:]) for p in (ROOT/"runs").rglob("match-*.json") if p.stem[6:].isdigit()}
        assert not seeds.intersection(known)
        assert (PACE/"decision.json").is_file() and not read(PACE/"decision.json")["promoted"]
        frozen_json(design,dict(seeds=groups,profiles=[file_hash(p/"features.json") for p in (base,candidate)],
            rationale="The forty archived match scores for the updated pass timing improved from 31 to 35 wins, 21 to 25 clean wins, 88 to 99 scored and 23 to 21 conceded. Assess the same frozen policy on the untouched forty reserved for the pace trial that ended after the screen. Run this comparison independently of the shared fresh cohort's result. Require both fresh cohorts to meet the original full-match criteria before selecting the new player. Count the reused archive only as development."))
    assert read(design)["seeds"]==groups and read(design)["profiles"]==[file_hash(p/"features.json") for p in (base,candidate)]
    with ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(play,name,arm,profile,groups,OUT) for arm,profile in (("current",base),("value",candidate))]
        for job in jobs:job.result()
    passed=compare(name,groups,OUT,OUT)
    deadline=monotonic()+1200
    while not (STUDY/"assessment.json").is_file():
        if monotonic()>deadline:raise TimeoutError("Awaiting the preregistered independent comparison")
        sleep(3)
    initial=read(STUDY/"assessment.json");fresh=read(OUT/"fresh.json")
    groups={"archived":read(STUDY/"screen.json")["totals"],"fresh_replication":fresh["totals"]}
    comparison=STUDY/"confirmation.json"
    if comparison.exists():
        other=read(comparison)
        groups["fresh_first"]=other["totals"]
        pairs=other["pairs"]+fresh["pairs"]
    else:pairs=fresh["pairs"]
    assert len({r["seed"] for r in pairs})==len(pairs)
    pooled={k:score_totals([r[k] for r in pairs]) for k in ("current","value")}
    selected=bool(initial["next_fresh_trial"] and passed)
    report=dict(promoted=selected,groups=groups,fresh_pairs=len(pairs),pooled_fresh=pooled,
        paired_uncertainty=differences([dict(current=r["current"],early_pass=r["value"]) for r in pairs]))
    frozen_json(OUT/"decision.json",report)
    ledger=read(LEDGER/"selection.json")
    assert LEDGER/ledger["player"] in (base,candidate)
    if selected:
        ledger.update(player=str(candidate.relative_to(LEDGER)),prior_player=str(base.relative_to(LEDGER)),
                      feature_sha256=file_hash(candidate/"features.json"),selected="Evaluate the forward outlet on each carrier's possession",
                      paired_report=str((OUT/"decision.json").relative_to(LEDGER)),
                      reason="Passed the wins, clean-win, goals-against and goal-difference criteria on both independent forty-match hard sets.")
    ledger["latest_per_reception_outlet"]=str((OUT/"decision.json").relative_to(LEDGER))
    save(LEDGER/"selection.json",ledger)
    print(report,flush=True)


if __name__=="__main__":main()
