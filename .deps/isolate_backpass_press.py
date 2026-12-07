"""Test a short press on a supported backward reception, leaving other play with the incumbent."""
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from branch_guard_receiver import PARENT
from match_store import save
from test_defensive_intent import OUT,better,evaluate
from test_restart_flight import qualification,twenty_clean_wins


if __name__=="__main__":
    project=OUT/"back-pass-only"
    project.mkdir(exist_ok=True)
    # Screening scored as often as brief pressure in the reserved branches, so keep its own control.
    reserved=json.loads((OUT/"same-position/backpass-confirmation.json").read_text())["totals"]
    assert reserved["brief"]["regain"]>reserved["usual"]["regain"] and reserved["brief"]["escape"]<reserved["screen"]["escape"]
    stages=dict(development=list(range(13053,13073)),confirmation=list(range(13073,13113)))
    save(project/"design.json",dict(stages=stages,
         test="At a supported backward reception only, compare the incumbent, an optional screen and an "
              "optional brief team press. No blanket first-touch challenges or runner tracking changes. "
              "Hold both comparison arms on goals scored, goals conceded, wins and clean wins and improve "
              "defensively against the incumbent. Repeat on forty new games before fresh qualification."))
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs={m:pool.submit(evaluate,stage,m,seeds,project) for m in ("original","backpass_screen","backpass")}
            result={m:j.result() for m,j in jobs.items()}
        save(project/(stage+".json"),result)
        c=result["backpass"]
        screen=result["backpass_screen"]
        passed=(c["actions"].get("high_chosen",0)>0 and better(c,result["original"])
                and c["goals_against"]<=screen["goals_against"]
                and all(c[k]>=screen[k] for k in ("wins","goals_for","clean_wins")))
        print(stage,{m:[a[k] for k in ("wins","clean_wins","goals_for","goals_against","actions")] for m,a in result.items()},passed,flush=True)
        if not passed:
            save(project/"decision.json",dict(stopped=stage))
            break
        if stage=="confirmation":
            folder,r=qualification(project/stage/"backpass","medium")
            audit(folder,PARENT,"paired-switch-only")
            save(project/"decision.json",dict(qualification=str(folder)))
            if r["passed"] and twenty_clean_wins(r["scores"]):
                qualification(folder,"hard")
