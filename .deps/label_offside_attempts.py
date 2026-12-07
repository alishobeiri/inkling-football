"""Link each open-play pass request to the first resulting receiver, turnover, or restart."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from audit_referee_offsides import ROOT, inspect
from match_store import load_match, save
from offside_attempt import facts, initial_request
from onside_passing import POWER

BASE=ROOT/"runs/hard-development"
OUT=BASE/"offside-attempt-risk"
SOURCES={"train":[("backward-lofts/development","archived"),("onside-at-kick/development","referee")],
         "tune":[("onside-support/development","referee")],
         "reserve":[("restart-reception/paired/development","native")]}
def refs(folder,level,p,source):
    if source=="native":
        dest=OUT/"referee"/(level+"-"+p.name)
        if not dest.exists():save(dest,inspect(p))
        return json.loads(dest.read_text())["offsides"]
    if source=="archived":
        return next(r["offsides"] for r in json.loads((BASE/f"onside-at-kick/archived-{level}.json").read_text()) if p.stem==f"match-{r['seed']}")
    return json.loads((folder/"referee"/(level+"-usual-"+p.name)).read_text())["offsides"]

def one(args):
    split,folder,level,path,source=args
    whistles={e["decision"] for e in refs(folder,level,path,source) if e["awarded_to"]==1}
    game=load_match(path);rows=game["decisions"]+[dict(state=game["final_state"])]
    data=[];attributed=set();in_flight_until=-1
    for i,r in enumerate(rows[:-1]):
        if i<in_flight_until or r["reply"] not in POWER or not initial_request(rows,i):continue
        s=r["state"];player=s["active"];end=i;label=False
        for j in range(i+1,min(len(rows),i+56)):
            z=rows[j]["state"];end=j
            if j-1 in whistles:
                label=True;attributed.add(j-1);break
            if z["score"]!=s["score"] or z["mode"]!="normal" or z["possession"][0]==1 or (z["possession"][0]==0 and z["possession"][1]!=player):break
            # A later independent attempt or shot belongs to its own decision.
            if j<len(rows)-1 and rows[j].get("reply") in (*POWER,"s") and initial_request(rows,j):break
        in_flight_until=end
        data.append(dict(x=facts(rows,i,r["reply"]),offside=label,i=i,seed=game["seed"],level=level,key=r["reply"],end=end))
    return data,len(whistles),len(attributed)
def run(split):
    (OUT/"referee").mkdir(exist_ok=True,parents=True)
    paths=[(split,BASE/f,l,p,source) for f,source in SOURCES[split] for l in ("medium","hard") for p in sorted((BASE/f/l/"usual").glob("match-*.json"))]
    assert len(paths)>=30
    with ProcessPoolExecutor(max_workers=3) as pool:groups=list(pool.map(one,paths))
    rows=[r for g,*_ in groups for r in g]
    stats=dict(fixtures=len(paths),requests=len(rows),whistles=sum(g[1] for g in groups),linked=sum(g[2] for g in groups))
    save(OUT/(split+"-passes.json"),dict(stats=stats,rows=rows))
    print(split,stats,flush=True)
if __name__=="__main__":run(sys.argv[1])
