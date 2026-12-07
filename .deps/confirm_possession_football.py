"""Replicate the receiver prompt on fresh matches using the user's goals-for/against objective."""
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from match_store import save
from test_possession_followup import CIRCULATION, OUT, measure, qualification, twenty_clean_wins


if __name__=="__main__":
    early=json.loads((OUT/"development.json").read_text())
    a,b=early["receiver"],early["draw"]
    assert a["goals_against"]==b["goals_against"] and a["goals_for"]>b["goals_for"] and a["wins"]==b["wins"]
    seeds=list(range(13491,13531))
    save(OUT/"goals-confirmation-design.json",dict(seeds=seeds,method=(
        "Keep the exact two players from the 16 development matches. The receiver player scored seven more "
        "and conceded the same six, although those six came in one more match. Use the previously reserved "
        "40 unused paired seeds to assess the user's goals-for and goals-against objective separately from "
        "the stricter development clean-win screen. Require no more conceded, no fewer wins, and no fewer "
        "goals for with an improvement in at least one goal total, plus more five-second retentions per "
        "opportunity. Report clean wins separately. Twenty clean wins on fresh medium still precede hard.")))
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={m:pool.submit(measure,"goals-confirmation",m,seeds) for m in ("draw","receiver")}
        r={m:j.result() for m,j in jobs.items()}
    a,b=r["receiver"],r["draw"]
    x,y=a["moves"],b["moves"]
    passed=(a["goals_against"]<=b["goals_against"] and a["goals_for"]>=b["goals_for"] and a["wins"]>=b["wins"]
            and (a["goals_against"]<b["goals_against"] or a["goals_for"]>b["goals_for"]) and x["intended_receiver"]
            and x["cases"] and y["cases"] and x["five"]*y["cases"]>y["five"]*x["cases"])
    save(OUT/"goals-confirmation.json",dict(results=r,passed=bool(passed)))
    print(r, bool(passed),flush=True)
    if passed:
        folder,qual=qualification(OUT/"goals-confirmation/receiver","medium")
        audit(folder,CIRCULATION/"confirmation/draw","paired-original-circulation")
        save(OUT/"goals-qualification.json",dict(qualification=str(folder),passed=qual["passed"]))
        if qual["passed"] and twenty_clean_wins(qual["scores"]):
            qualification(folder,"hard")
