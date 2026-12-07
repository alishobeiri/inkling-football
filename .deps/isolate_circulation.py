"""Compare identical opening decisions followed by independent play, an early pass, or a delayed pass."""
from concurrent.futures import ThreadPoolExecutor
import json
from time import monotonic,sleep

from audit_new_qualifications import audit
from branch_guard_receiver import PARENT
from match_store import save
from test_circulation import OUT,measure
from test_restart_flight import qualification,twenty_clean_wins


if __name__=="__main__":
    stages=json.loads((OUT/"design.json").read_text())["stages"]
    dev=json.loads((OUT/"development.json").read_text())
    assert dev["draw"]["clean_wins"]>dev["original"]["clean_wins"]
    save(OUT/"timing-design.json",dict(stages=stages,
         question="Are the improved opening results from the slower first touch, the subsequent pass, or "
                  "waiting before passing? Use exactly the same first prompt and opening window in all three. "
                  "Retain a timing control for fresh qualification only if it improves clean wins or concessions "
                  "over the incumbent in both cohorts, holds the other and wins with at least 90% of goals "
                  "scored, and matches or exceeds the delayed player on total clean wins over both cohorts."))
    survivors=["coast","settle"]
    total={m:0 for m in (*survivors,"draw")}
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=len(survivors)) as pool:
            jobs={m:pool.submit(measure,stage,m,seeds) for m in survivors}
            r={m:v.result() for m,v in jobs.items()}
        deadline=monotonic()+1800
        while not (OUT/(stage+".json")).exists():
            if monotonic()>deadline:
                raise TimeoutError("Missing paired circulation scores")
            sleep(3)
        reference=json.loads((OUT/(stage+".json")).read_text())
        b=reference["original"]
        total["draw"]+=reference["draw"]["clean_wins"]
        for m,v in r.items():
            total[m]+=v["clean_wins"]
        survivors=[m for m,v in r.items() if v["actions"].get("plans_started",0)>0 and v["wins"]>=b["wins"]
                   and v["goals_for"]>=.9*b["goals_for"] and v["clean_wins"]>=b["clean_wins"] and v["goals_against"]<=b["goals_against"]
                   and (v["clean_wins"]>b["clean_wins"] or v["goals_against"]<b["goals_against"])]
        save(OUT/("timing-"+stage+".json"),dict(results=r,eligible=survivors))
        print(stage,{m:[v[k] for k in ("wins","clean_wins","goals_for","goals_against")] for m,v in r.items()},survivors,flush=True)
        if not survivors:
            break
    survivors=[m for m in survivors if total[m]>=total["draw"]]
    if not survivors:
        save(OUT/"timing-decision.json",dict(selected=None))
    else:
        selected=max(survivors,key=lambda m:(total[m],-r[m]["goals_against"],r[m]["goals_for"]))
        folder,res=qualification(OUT/"confirmation"/selected,"medium")
        audit(folder,PARENT,"paired-switch-only")
        save(OUT/"timing-decision.json",dict(selected=selected,qualification=str(folder)))
        if res["passed"] and twenty_clean_wins(res["scores"]):
            qualification(folder,"hard")
