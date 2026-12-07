"""Check what happened to each requested cutback and what the frozen pass model expected."""
from collections import Counter
import json
from math import dist,hypot

from branch_runner_or_carrier import ROOT
from match_store import load_match,save
from opponent_receiver import weights
from pass_destination import forecast
from passing_targets import held_key
from tactical_context import xy
from test_wing_cutback import OUT,deliveries


def details(g,event,model):
    rows=g["decisions"]+[dict(state=g["final_state"])]
    i=event["tick"]
    s=rows[i]["state"]
    n=s["active"]
    shirt,confidence,completion,nominal=forecast(rows,i,"p",model)
    prior=[]
    for j in range(i-1,max(-1,i-13),-1):
        r=rows[j]
        if r["state"]["possession"]!=[0,n] or r["state"]["mode"]!="normal" or r["state"]["score"]!=s["score"]:
            break
        if r["reply"] in ("p","h","l","s"):
            prior.append([i-j,r["reply"]])
    launch=None
    for j in range(i,min(event["receipt"],len(rows)-1,i+16)):
        a,b=rows[j]["state"],rows[j+1]["state"]
        if a["possession"]!=[0,n] or b["mode"]!="normal" or b["score"]!=s["score"]:
            break
        va,vb=xy(a["ball_direction"]),xy(b["ball_direction"])
        if hypot(*vb)*544>7 and dist(va,vb)*544>5:
            launch=j
            break
    return dict(**event,predicted=shirt,nominal=nominal,completion=completion,confidence=confidence,
                prior=prior,launch_delay=None if launch is None else launch-i,
                aim_changed_at_launch=launch is not None and held_key(rows[launch]["state"])!=held_key(s))


if __name__=="__main__":
    cfg=json.loads((ROOT/"runs/tinker-imitation/concession-risk/pass-counter-risk/destination/validation.json").read_text())["config"]
    model=weights(cfg["path"],cfg["sha256"])
    result={}
    for mode in ("regular","cutback"):
        incidents=[]
        for p in sorted((OUT/"development"/mode).glob("match-*.json")):
            g=load_match(p)
            incidents.extend(details(g,e,model) for e in deliveries(g))
        counts={}
        for label,predicate in (("all",lambda r:True),("pending_kick",lambda r:bool(r["prior"])),
                                ("new_kick",lambda r:not r["prior"]),("prediction_agrees",lambda r:r["predicted"]==r["target"]),
                                ("agrees_and_likely",lambda r:r["predicted"]==r["target"] and r["confidence"]>=.35)):
            c=Counter()
            for event in filter(predicate,incidents):
                c.update(attempts=1,named=event["result"]=="named",lost=event["result"]=="opponent",
                         launched=event["launch_delay"] is not None,changed_heading=event["aim_changed_at_launch"])
            counts[label]=c
        result[mode]=dict(counts=counts,events=incidents)
        print(mode,counts,flush=True)
    save(OUT/"receiver-and-windup-audit.json",result)
