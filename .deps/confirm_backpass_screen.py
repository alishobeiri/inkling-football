"""Check whether screening the forward outlet after a back pass reproduces the clean-win gain."""
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from branch_guard_receiver import PARENT
from match_store import save
from test_defensive_intent import OUT,better,evaluate
from test_restart_flight import qualification,twenty_clean_wins


if __name__=="__main__":
    root=OUT/"back-pass-only"
    previous=json.loads((root/"development.json").read_text())
    b,c=previous["original"],previous["backpass_screen"]
    assert c["goals_against"]<b["goals_against"] and c["clean_wins"]>b["clean_wins"] and c["goals_for"]==b["goals_for"]
    seeds=json.loads((root/"design.json").read_text())["stages"]["confirmation"]
    save(root/"screen-confirmation-design.json",dict(seeds=seeds,
         reason="Screening alone had two more clean wins, one fewer goal conceded, equal scoring and one fewer "
                "win in twenty. Freeze this exploratory control and the original on the reserved forty seeds. "
                "Before qualification require no lost wins or goals, no additional concessions and a defensive gain."))
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={m:pool.submit(evaluate,"confirmation",m,seeds,root) for m in ("original","backpass_screen")}
        result={m:j.result() for m,j in jobs.items()}
    save(root/"screen-confirmation.json",result)
    c=result["backpass_screen"]
    passed=better(c,result["original"]) and c["actions"].get("screen_only_chosen",0)>0
    print({m:[v[k] for k in ("wins","clean_wins","goals_for","goals_against")] for m,v in result.items()},passed,flush=True)
    if passed:
        folder,r=qualification(root/"confirmation/backpass_screen","medium")
        audit(folder,PARENT,"paired-switch-only")
        save(root/"screen-decision.json",dict(qualification=str(folder)))
        if r["passed"] and twenty_clean_wins(r["scores"]):
            qualification(folder,"hard")
    else:
        save(root/"screen-decision.json",dict(stopped="confirmation"))
