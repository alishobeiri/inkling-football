"""Evaluate a five-second goals–regains tradeoff using complete Hard fixtures."""
from pathlib import Path
from time import sleep

from compare_clean_defenses import frozen_json
from evaluate_the_trailing_marker_handoff import OUT, POLICY
from hard_evals import check, read, signature
from match_store import save
from play_defensive_context_through_full_time import main as play, settings, study


def main():
    grades = {group:read(OUT/(group+"-result.json"))["inkling"] for group in ("public","archived")}
    check(grades["public"]["passed"] and not grades["archived"]["passed"], "Different replay screening outcome")
    check(all(r["after"] < r["before"] for r in grades.values()), "No repeatable reduction in replay goals")
    public = study(POLICY)/"scorecard.json"
    frozen_json(OUT/"full-match-plan.json", dict(
        coach=settings(POLICY), script=signature(Path(__file__)), replay=grades,
        method="The archived replay lost one secure regain and failed the original drill. Evaluate the frozen "
               "handover separately on the complete match objective. Advance from 40 public full games to 60 "
               "archived and then 40 fresh full fixtures only when the established full-match gate passes at "
               "each stage. Retain every fixture, including those with no changed action."))
    while not public.exists():
        sleep(15)
    results = {}
    for suffix in ("","-archive","-confirmation"):
        policy = POLICY+suffix
        check(settings(policy)==read(OUT/"full-match-plan.json")["coach"], "Handover policy changed")
        if suffix:
            play(policy)
        card = read(study(policy)/"scorecard.json")
        results[policy] = dict(matches=card["matches"],totals=card["totals"],checks=card["checks"],passed=card["passed"])
        save(OUT/"full-match-results.json",results)
        print(policy,card["totals"],card["passed"],flush=True)
        if not card["passed"]:
            break


if __name__ == "__main__":
    main()
