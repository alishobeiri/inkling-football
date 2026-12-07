"""Qualify the possession receiver on match results and separately audit turnovers and territorial exits."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from branch_runner_or_carrier import ROOT
from match_store import load_match,save
from own_half_possessions import own_half_outcomes
from test_possession_followup import OUT,CIRCULATION,qualification,twenty_clean_wins


def territory(folder):
    c=Counter()
    for p in sorted(folder.glob("match-*.json")):
        c.update(own_half_outcomes(load_match(p)))
    return c


if __name__=="__main__":
    check=json.loads((OUT/"goals-confirmation.json").read_text())
    r=check["results"]
    a,b=r["receiver"],r["draw"]
    assert a["wins"]>=b["wins"] and a["clean_wins"]>b["clean_wins"] and a["goals_for"]>b["goals_for"] and a["goals_against"]<b["goals_against"]
    save(OUT/"match-result-qualification-design.json",dict(reason=(
        "The receiver instruction improved both goal totals and clean wins at equal wins on 40 reserved "
        "matches following a 16-match development sample. Five-second retention did not improve on the "
        "40. Keep that secondary result separate. Qualify the frozen player because improved scoring, fewer "
        "concessions and clean wins are the user's primary match objectives. Compare the same incumbent "
        "on the fresh seeds and report losses in our own half and controlled exits over halfway.")))
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={m:pool.submit(territory,OUT/"goals-confirmation"/m) for m in ("draw","receiver")}
        exposures={m:j.result() for m,j in jobs.items()}
    save(OUT/"confirmation-own-half.json",exposures)
    print("own half",exposures,flush=True)
    fresh,result=qualification(OUT/"goals-confirmation/receiver","medium")
    audit(fresh,CIRCULATION/"confirmation/draw","paired-original-circulation")
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={m:pool.submit(territory,folder) for m,folder in (("draw",fresh/"paired-original-circulation"),("receiver",fresh))}
        current={m:j.result() for m,j in jobs.items()}
    save(OUT/"match-result-qualification.json",dict(fresh=str(fresh),passed=result["passed"],own_half=current))
    print("fresh own half",current,flush=True)
    if result["passed"] and twenty_clean_wins(result["scores"]):
        qualification(fresh,"hard")
