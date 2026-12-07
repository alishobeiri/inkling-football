"""Find a common-state first divergence that demonstrates an actual second-runner screen."""
from concurrent.futures import ProcessPoolExecutor
import json,sys
from audit_final_receptions import OUT
from match_store import load_match,save
from pass_defender_assignment import briefing
def one(path):
    g=load_match(path);b=load_match(path.parent.parent/"usual"/path.name);rows=g["decisions"];base=b["decisions"]
    i=next((j for j,(r,a) in enumerate(zip(rows,base)) if r["reply"]!=a["reply"]),None)
    if i is None:return None
    assert rows[i]["state"]==base[i]["state"]
    cue=briefing(g,i)
    if not cue:return None
    counts={}
    for m,rs in (("usual",base),("screen",rows)):
        s=rs[i]["state"];first=None;recovered=None;score=None;box=False
        for j in range(i+1,min(len(rs),i+121)):
            z=rs[j]["state"]
            if z["score"]!=s["score"]:score=[j-i,z["score"][0]-s["score"][0],z["score"][1]-s["score"][1]];break
            if first is None and z["possession"][0]==1:first=[j-i,z["possession"][1]]
            if recovered is None and z["possession"][0]==0:recovered=j-i
            if z["possession"][0]==1 and z["ball"][0]<-.69 and abs(z["ball"][1])*83.6<20.2 and recovered is None:box=True
        counts[m]=dict(score=score,first=first,regain=recovered,box=box,key=rs[i]["reply"])
    return dict(path=str(path),seed=g["seed"],level=path.parents[1].name,tick=i,text=cue[0],counts=counts)
def run(stage):
    folder=OUT/"full-second"/stage
    with ProcessPoolExecutor(max_workers=2) as pool:records=[r for r in pool.map(one,sorted(folder.glob("*/screen_second/match-*.json"))) if r]
    save(folder/"example-positions.json",records)
    for r in records:
        a,b=[r["counts"][m] for m in ("usual","screen")]
        if a["score"] and a["score"][2] and not (b["score"] and b["score"][2]):print(r,flush=True)
if __name__=="__main__":run(sys.argv[1])
