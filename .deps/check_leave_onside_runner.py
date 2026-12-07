"""Measure what happened after each observable leave-the-ball opportunity in complete recorded games."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from fit_receiver_offside_risk import OUT as HIST
from leave_onside_runner import opportunity
from match_store import load_match,save
from probe_contested_outlet import BASE

OUT=HIST/"leave-the-pass"
def one(path):
    game=load_match(path);rows=game["decisions"];level=path.parents[1].name
    ref=path.parents[2]/"referee"/(level+"-"+path.parent.name+"-"+path.name)
    calls={r["decision"] for r in json.loads(ref.read_text())["offsides"] if r["awarded_to"]==1}
    used=set();result=[]
    for i in range(1,len(rows)-50):
        hit=opportunity(rows,i)
        if not hit or hit[0] in used:continue
        release,shirt,other,k=hit;used.add(release)
        tag="no first touch"
        for j in range(i+1,min(i+50,len(rows))):
            z=rows[j]["state"]
            if j-1 in calls:tag="offside";break
            if z["mode"]!="normal" or z["score"]!=rows[i]["state"]["score"]:tag="other stoppage";break
            side,n=z["possession"]
            if side>=0:
                tag="their possession" if side==1 else "onside teammate" if n==other else "our other touch"
                break
        result.append(dict(path=str(path),level=level,seed=game["seed"],tick=i,release=release,shirt=shirt,support=other,button=k,outcome=tag))
    return result

def run():
    OUT.mkdir(exist_ok=True)
    specs={"development":sorted((BASE/"confirmation").glob("*/guard/match-*.json")),
           "reserve":[p for label in ("onside-aim-agreement","onside-aim-through-contact") for p in sorted((BASE.parent/label/"development").glob("*/usual/match-*.json"))]}
    for split,paths in specs.items():
        with ProcessPoolExecutor(max_workers=2) as p:records=[r for g in p.map(one,paths) for r in g]
        c=Counter(r["outcome"] for r in records)
        save(OUT/(split+"-opportunities.json"),dict(fixtures=len(paths),counts=c,records=records))
        print(split,len(records),c,flush=True)
if __name__=="__main__":run()
