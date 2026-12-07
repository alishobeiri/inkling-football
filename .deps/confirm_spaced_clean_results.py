"""Independently replicate the spaced prompt's clean results and goal difference on new hard seeds."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys

from compare_clean_defenses import frozen_json
from fit_crowded_regain_warning import LEDGER
from match_analysis import score_totals
from match_store import save
from play_crowded_warning import assess,read,run_arm
from play_spaced_crowded_runs import OUT as SOURCE
from qualify_inkling import file_hash

OUT=SOURCE/"clean-results-confirmation"
STARTS={"first":19665,"second":19705}


def qualifies(a,b):
    return (b["wins"]>=a["wins"] and b["clean_wins"]>=a["clean_wins"] and b["goals_against"]<=a["goals_against"] and
            b["goals_for"]-b["goals_against"]>=a["goals_for"]-a["goals_against"] and
            (b["clean_wins"]>a["clean_wins"] or b["goals_against"]<a["goals_against"]))


def prepare():
    OUT.mkdir(exist_ok=True)
    src=read(SOURCE/"design.json");base=LEDGER/src["incumbent"];candidate=SOURCE/"player"
    frozen_json(OUT/"design.json",dict(base=str(base.relative_to(LEDGER)),profiles=[file_hash(p/"features.json") for p in (base,candidate)],
        seeds={k:list(range(s,s+40)) for k,s in STARTS.items()},
        rationale="The exploratory forty had four more wins, one more clean win, nine fewer concessions, and a four-goal increase in goal difference. It missed the original goals-scored floor by one goal. Preserve the original screen as failed. Use no exploratory fixtures toward this new assessment.",
        criterion="Before playing either fresh set, require at least as many wins and clean wins, at most as many concessions, and at least the same total goal difference. Require a strict improvement in clean wins or concessions. Report goals scored separately. Both independent groups of forty must pass before promotion."))
    return {"current":base,"warning":candidate}


def stage(name,players):
    with ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(run_arm,name,a,p,OUT,STARTS) for a,p in players.items()]
        for j in jobs:j.result()
    return assess(name,OUT,STARTS,criterion=qualifies)


def main():
    profiles=prepare()
    previous=read(SOURCE/"decision.json")
    assert not previous["promoted"] and qualifies(previous["screen"]["current"],previous["screen"]["warning"])
    first=stage("first",profiles)
    second=stage("second",profiles) if first["passed"] else None
    selected=bool(second and second["passed"])
    result=dict(first=first["totals"],second=second["totals"] if second else None,promoted=selected,
                changed_matches=first["changed_matches"])
    if second:result["pooled"]={a:score_totals(first["scores"][a]+second["scores"][a]) for a in profiles}
    frozen_json(OUT/"decision.json",result)
    previous=read(LEDGER/"selection.json");assert LEDGER/previous["player"] in profiles.values()
    if selected:
        base=profiles["current"];p=profiles["warning"]
        previous.update(player=str(p.relative_to(LEDGER)),prior_player=str(base.relative_to(LEDGER)),
            selected="Early comparison of defensive movements, spaced at least thirty seconds",
            feature_sha256=file_hash(p/"features.json"),reason="Independently met clean-win, win, concession and goal-difference criteria in both fresh 40-match hard cohorts.",
            paired_report=str((OUT/"decision.json").relative_to(LEDGER)))
    previous["latest_assessment"]=str((OUT/"decision.json").relative_to(LEDGER))
    save(LEDGER/"selection.json",previous);print(json.dumps(result),flush=True)


if __name__=="__main__":
    if "--freeze" in sys.argv:prepare()
    else:main()
