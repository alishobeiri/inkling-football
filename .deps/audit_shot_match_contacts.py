"""Measure shots, saved rebounds and penalties in the full paired shot-defense matches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time
from compare_predicted_shot_matches import OUT,SEEDS
from match_store import load_match,save
from trace_native_concessions import scan

def one(job):
    path,dest=job
    g=load_match(path);z=scan((path,dest))
    shots={(e["tick"],e["shirt"]) for e in z["touches"] if e["team"]==1 and e["action"]=="shot" and e["type"]=="kicked"}
    parries={e["tick"] for e in z["touches"] if e["team"]==0 and e["shirt"]==0 and e["action"]=="deflect"}
    counts=Counter(shots=len(shots),penalties=0,goals_after_parry=0)
    for t in z["conceded"]:
        latest=next((p for p in sorted(parries,reverse=True) if 0<t-p<=20),None)
        if latest is not None and any(latest<a<t for a,b in shots):counts["goals_after_parry"]+=1
    for i,r in enumerate(g["decisions"][1:],1):
        s=r["state"]
        if s["mode"]=="penalty" and s["ball"][0]<0 and g["decisions"][i-1]["state"]["mode"]!="penalty":counts["penalties"]+=1
    return dict(seed=g["seed"],**counts)

def main(stage):
    root=OUT/stage
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs={};results={"usual":[],"block":[]};pending=[(m,s) for s in SEEDS[stage] for m in results]
        while jobs or pending:
            for m,s in pending.copy():
                if len(jobs)>=5:break
                p=root/"medium"/m/f"match-{s}.json"
                if not p.exists():continue
                d=root/"native"/m;d.mkdir(parents=True,exist_ok=True)
                jobs[pool.submit(one,(p,d))]=m;pending.remove((m,s))
            for j in list(jobs):
                if j.done():results[jobs.pop(j)].append(j.result())
            if jobs or pending:time.sleep(1)
    totals={}
    for m,rs in results.items():
        assert {r["seed"] for r in rs}==set(SEEDS[stage])
        totals[m]={k:sum(r[k] for r in rs) for k in ("shots","penalties","goals_after_parry")}
    save(root/"native-shot-results.json",dict(totals=totals,games=results));print(totals,flush=True)

if __name__=="__main__":main(sys.argv[1])
