"""Test the first outfield response to a visible parry with the genuine single-player controls."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,CACHE
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from parried_shot import SYSTEM,menu
from predicted_shot_defense import system_for_options
from phase_controls import keys_for,options
from probe_moving_short_target import engine
from trace_native_concessions import OUT as PARENT,source

OUT=PARENT/"recover-the-parry"
GROUPS=("official","development","confirmation","training_early","training_later","test_new")

def scan(job):
    stage,path=job;g=load_match(path);rows=g["decisions"];controls=keys_for(*options(g["features"]));es=[];seen=set()
    native=json.loads((PARENT/stage/path.name).read_text())
    deflections={e["tick"] for e in native["touches"] if e["team"]==0 and e["shirt"]==0 and e["action"]=="deflect"}
    for i,r in enumerate(rows):
        f=menu(rows,i,r["reply"],controls)
        if not f or f["release"] in seen or i+130>=len(rows):continue
        seen.add(f["release"]);es.append(dict(seed=g["seed"],tick=i,actual_deflection=f["release"]-1 in deflections,**f))
    return es

def plan(stage):
    OUT.mkdir(exist_ok=True);dest=OUT/(stage+"-positions.json")
    frozen_json(OUT/"design.json",dict(method="In all 120 fixtures detect the loose ball turning out from beside our goalkeeper in real time. Project 0.1 to 0.4 seconds of travel and compare active outfielders with arriving rivals. Offer a single switch only if another shirt is substantially closer, otherwise show the reachable block/clearance. Match every trigger from both arms against the same native state. Record which shirt was actually selected next. Keep the same player for all later decisions. The triggering qualification is illustrative. Require fewer total goals against, no added penalties or lost goals for, and a clean-win benefit on fresh fixtures before promotion."))
    if not dest.exists():
        with ProcessPoolExecutor(max_workers=2) as pool:es=[e for group in pool.map(scan,[(stage,p) for p in sorted(source(stage).glob("match-*.json"))]) for e in group]
        save(dest,es)
    return json.loads(dest.read_text())

def first(cs):
    def choose(rows,i,k,f,ask):
        z=menu(rows,i,k,cs);assert z and all(z[n]==f[n] for n in z)
        return ask(system_for_options(SYSTEM,z["options"]),z["text"])
    return choose

def main(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");es=plan(stage);src=source(stage)
    seeds=sorted({e["seed"] for e in es});db=DecisionCache(CACHE,"",(src/"sampler-checkpoint.txt").read_text().strip())
    try:rs=collect([src/f"match-{s}.json" for s in seeds],stage,db,OUT,__file__) if seeds else []
    finally:db.db.close()
    assert len(rs)==len(es);c={}
    for arm in ("usual","rebound"):
        count=Counter()
        for r in rs:
            e=r["event"];v=r["outcomes"][arm];count["real_parry"]+=e["actual_deflection"];count["changed"]+=v["buttons"][0]!=e["key"]
            if v["buttons"][0]=="w":
                count["asked_switch"]+=1;count["received_named_shirt"]+=v["active"][1]==e["best"]
                count["different_to_baseline"]+=v["active"][1]!=r["outcomes"]["usual"]["active"][1]
            for k in ("ga","gf","opponent_penalties"):count[k]+=v[k]
            count["shots"]+=len(v["shots"]);count["regained_in_3s"]+=v["regained"] is not None and v["regained"]<=30
        c[arm]=count
    save(OUT/(stage+".json"),dict(cases=len(rs),counts=c,events=rs));print(stage,len(rs),c,flush=True)

if __name__=="__main__":
    if sys.argv[1]=="--engine":
        p=Path(sys.argv[2]);cs=keys_for(*options(json.loads((p.parent/"features.json").read_text())))
        engine(p,sys.argv[3],opening=first(cs),output=OUT,variant="rebound",measure_defense=True)
    elif sys.argv[1]=="scan":
        for s in GROUPS:print(s,len(plan(s)),flush=True)
    else:main(sys.argv[1])
