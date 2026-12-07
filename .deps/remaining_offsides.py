"""Trace each residual native offside in the revised policy back to the original pass request."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from label_offside_attempts import OUT
from trace_offside_contacts import trace
from match_store import load_match,save
from offside_attempt import facts,initial_request,log_odds
from onside_passing import POWER

BASE=OUT/"complete-review"/"confirmation"
def inspect(p):
    level=p.parents[1].name;g=load_match(p);fs=g["features"]["pass_review"];rows=g["decisions"]
    calls=json.loads((BASE/"referee"/(level+"-guard-"+p.name)).read_text())["offsides"]
    cases=[]
    for event in calls:
        if event["awarded_to"]!=1:continue
        end=event["decision"];e=trace(g,end)
        record=dict(level=level,seed=g["seed"],whistle=end,**e)
        if "earliest_button" in e and e.get("key") in POWER:
            i=e["earliest_button"];r=rows[i];s=r["state"];k=e["key"]
            record["initial_eligible"]=initial_request(rows,i)
            record["initial_reconsidered"]=r.get("proposed_reply") is not None and r["proposed_reply"]!=r["reply"]
            record["projected_high_risk"]=log_odds(facts(rows,i,k),fs["model"])>=fs["cut"]
            record["actual_offside_shirt_at_button"]=e["margin_at_button"]>0
            record["same_estimated_shirt"]=e["estimated_recipient_at_button"]==e["estimated_touch"]
            record["x_m"]=round(s["ball"][0]*54.4,1)
        cases.append(record)
    return cases
if __name__=="__main__":
    import time
    while not (BASE/"referee-counts.json").exists():time.sleep(2)
    with ProcessPoolExecutor(max_workers=3) as pool:cases=[e for items in pool.map(inspect,sorted(BASE.glob("*/guard/match-*"))) for e in items]
    counts=Counter(e["category"] for e in cases)
    observed=[e for e in cases if "initial_eligible" in e]
    detail={k:sum(e[k] for e in observed) for k in ("initial_eligible","initial_reconsidered","projected_high_risk","actual_offside_shirt_at_button","same_estimated_shirt")}
    save(BASE/"remaining-offsides.json",dict(total=len(cases),categories=counts,linked_to_kick=len(observed),button_details=detail,records=cases))
    print(len(cases),counts,len(observed),detail,Counter(e["key"] for e in observed))
