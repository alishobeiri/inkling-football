"""Give Inkling a timely chance to cover the shooting lane, with actual native shots as outcomes."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import sys
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache
from forecast_native_shots import OUT as PARENT
from match_store import load_match,save
from phase_controls import keys_for,options
from probe_moving_short_target import engine
from trace_native_concessions import source

OUT=PARENT/"block-the-shot"
from predicted_shot_defense import SYSTEM,options_at,system_for_options,threat

@lru_cache(maxsize=1)
def model():return json.loads((PARENT/"model.json").read_text())

def menu(rows,i,key,controls,allow_switch=True):
    if threat(rows,i,model()):return options_at(rows[i]["state"],key,controls,allow_switch)

def controls(stage):
    fs=json.loads((source(stage)/"features.json").read_text())
    return keys_for(*options(fs))

def plan(stage):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(description="On each frozen timely-shot warning, offer Inkling the aiming direction toward the projected shooting lane. When another defender covers it much sooner it can request a switch. When the ball is reachable from the side/front it can try a native slide. The original action stays available. Remind it for at most five ticks only while the original carrier and warning persist. Check native shot contacts, goals, regains, penalties and dangerous free kicks at 13 seconds. Test on every warning in each of the two disjoint 20-match forecast validation groups. Require fewer concessions jointly, no more in either group, no additional penalties in either, at least as many pooled goals for and at least five changed openings per group before full-match comparison."))
    assert json.loads((PARENT/"validation.json").read_text())["passed"]
    dest=OUT/(stage+"-positions.json")
    if not dest.is_file():
        es=json.loads((PARENT/(stage+"-warnings.json")).read_text());result=[];cs=controls(stage)
        for seed in sorted({e["seed"] for e in es}):
            rs=load_match(source(stage)/f"match-{seed}.json")["decisions"]
            for e in (q for q in es if q["seed"]==seed):
                i=e["tick"];f=menu(rs,i,rs[i]["reply"],cs)
                if f:result.append(dict(seed=seed,tick=i,**f))
        save(dest,result)
    return json.loads(dest.read_text())

def callbacks(stage):
    cs=controls(stage)
    def first(rows,i,k,f,ask):
        z=menu(rows,i,k,cs);assert z and all(z[name]==f[name] for name in z)
        return ask(system_for_options(SYSTEM,z["options"]),z["text"])
    def follow(rows,start,i,k,f,ask):
        if i-start>5 or rows[start]["reply"] in (f["key"],"t"):return k
        if any(r["state"]["mode"]!="normal" or r["state"]["score"]!=rows[start]["state"]["score"]
               or r["state"]["possession"]!=[1,f["carrier"]] for r in rows[start+1:i+1]):return k
        if any(r.get("reply")=="t" for r in rows[start:i]):return k
        z=menu(rows,i,k,cs,False)
        return ask(system_for_options(SYSTEM,z["options"]),z["text"]) if z else k
    return first,follow

def main(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");es=plan(stage);src=source(stage)
    seeds=sorted({e["seed"] for e in es});db=DecisionCache(CACHE,"",(src/"sampler-checkpoint.txt").read_text().strip())
    try:rs=collect([src/f"match-{s}.json" for s in seeds],stage,db,OUT,__file__) if seeds else []
    finally:db.db.close()
    assert len(rs)==len(es)
    result={};native={}
    for seed in seeds:
        v=json.loads((PARENT.parent/stage/f"match-{seed}.json").read_text())
        native[seed]={(e["tick"],e["ms"],e["shirt"]) for e in v["touches"] if e["team"]==1 and e["action"]=="shot" and e["type"]=="kicked"}
    for m in ("usual","block"):
        c=Counter()
        for r in rs:
            e=r["event"];a=r["outcomes"][m]
            c["changed"]+=e["key"]!=a["buttons"][0];c["shots"]+=len(a["shots"])
            c["regained"]+=a["regained"] is not None;c["regained_within_3s"]+=a["regained"] is not None and a["regained"]<=30
            for k in ("gf","ga","opponent_penalties","opponent_free_kicks"):c[k]+=a[k]
            if m=="usual":assert {tuple(t) for t in a["shots"]}<=native[e["seed"]]
        result[m]=c
    save(OUT/(stage+".json"),dict(positions=len(rs),counts=result,events=rs));print(stage,len(rs),result,flush=True)

if __name__=="__main__":
    if sys.argv[1]=="--engine":
        p=Path(sys.argv[2]);stage=sys.argv[3];begin,follow=callbacks(stage)
        engine(p,stage,opening=begin,follow=follow,output=OUT,variant="block",measure_defense=True)
    elif sys.argv[1]=="scan":
        for s in ("official","test_new"):print(s,len(plan(s)),flush=True)
    else:main(sys.argv[1])
