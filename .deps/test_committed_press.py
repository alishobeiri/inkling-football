"""Compare renewing the press across a pass with ending it when the carrier changes."""
import json
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep

from audit_new_qualifications import audit
from branch_guard_receiver import PARENT
from match_store import save
from test_defensive_intent import OUT, better, evaluate
from test_restart_flight import qualification, twenty_clean_wins


if __name__=="__main__":
    path=OUT/"sustained"
    path.mkdir(exist_ok=True)
    stages=json.loads((OUT/"design.json").read_text())["stages"]
    save(path/"design.json",dict(stages=stages,test="Use the same initial high-press trigger, actions and "
         "hosted system. Allow Inkling to screen the outlet across a lateral or backward pass and renew the "
         "native teammate call for up to three seconds, with an exit on every screening decision. End on "
         "a clean escape, loss of cover, stoppage or regain. Require an observed continuation, no worse "
         "goal totals, wins or clean wins, and fewer concessions or more clean wins than all other arms."))
    for stage,seeds in stages.items():
        candidate = evaluate(stage,"commit",seeds)
        controls=OUT/(stage+".json")
        deadline=monotonic()+1800
        while not controls.is_file() and not (OUT/"decision.json").is_file():
            if monotonic()>deadline:
                raise TimeoutError(f"Paired {stage} controls are incomplete")
            sleep(3)
        with ThreadPoolExecutor(max_workers=4) as pool:
            if controls.exists():
                result=json.loads(controls.read_text())
            else:
                result={}
            result["commit"]=candidate
            needed=[m for m in ("original","local","high") if m not in result]
            jobs={m:pool.submit(evaluate,stage,m,seeds) for m in needed}
            result.update({m:j.result() for m,j in jobs.items()})
        save(path/(stage+".json"),result)
        c=result["commit"]
        played=sum(c["actions"].get(k,0) for k in ("screening_after_one_second","screening_new_carrier"))>0
        passed=played and all(better(c,result[m]) for m in ("original","local","high"))
        print(stage,c["wins"],c["clean_wins"],c["goals_for"],c["goals_against"],c["actions"],passed,flush=True)
        if not passed:
            save(path/"decision.json",dict(stopped=stage))
            break
        if stage=="confirmation":
            folder,r=qualification(OUT/stage/"commit","medium")
            audit(folder,PARENT,"paired-switch-only")
            save(path/"decision.json",dict(qualification=str(folder)))
            if r["passed"] and twenty_clean_wins(r["scores"]):
                qualification(folder,"hard")
