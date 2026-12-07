"""Measure immediate dispossessions from native pass contacts and real player control."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import dist
import json

from match_store import load_match,save
from measure_pass_retention import GROUPS,LOGS,OUT
from shot_preparation import metres
from trace_native_concessions import source

PASS={"short pass","long pass","high pass"}


def measure(job):
    stage,path=job;game=load_match(path);rows=game["decisions"]
    log=json.loads((LOGS/stage/path.name).read_text());events=defaultdict(list)
    for e in log["touches"]:events[e["tick"]].append(e)
    cases=[]
    for e in log["touches"]:
        i=e["tick"];n=e["shirt"]
        if (e["team"]!=0 or not n or e["action"] not in PASS or e["type"]!="kicked"
                or i<0 or i+70>=len(rows)):continue
        initial=rows[i]["state"]
        if initial["mode"]!="normal" or initial["ball"][0]>=0 or initial["active"]!=n:continue
        # End attribution when another kick by the passer or an opponent intervenes.
        for j in range(i+1,i+61):
            s=rows[j]["state"];team,shirt=s["possession"]
            if team==1 or s["mode"]!="normal" or s["score"]!=initial["score"]:break
            if team==0 and shirt!=n:
                x=metres(s["ours"][shirt])
                gap=min(dist(x,metres(p)) for p,on in zip(s["theirs"],s["theirs_active"]) if on)
                ending="retained"
                for t in range(j,j+11):
                    z=rows[t]["state"]
                    if z["score"][0]>s["score"][0]:ending="shot";break
                    if z["mode"]!="normal" or z["score"]!=s["score"]:ending="stoppage";break
                    if z["possession"][0]==1:ending="lost";break
                    if any(v["team"]==0 and v["action"]=="shot" and v["type"]=="kicked" for v in events[t]):
                        ending="shot";break
                cases.append(dict(seed=game["seed"],kick=i,action=e["action"],first=j,receiver=shirt,gap=gap,ending=ending))
                break
            if any(v["type"]=="kicked" and (v["team"]==1 or v["team"]==0 and v["shirt"]==n
                       and v["action"] in PASS|{"shot"}) for v in events[j]):break
    return cases


def main():
    jobs=[(s,p) for s in GROUPS for p in sorted(source(s).glob("match-*.json"))]
    assert len({p.stem for _,p in jobs})==len(jobs)==120
    with ProcessPoolExecutor(max_workers=3) as pool:rs=[r for v in pool.map(measure,jobs) for r in v]
    counts={}
    for key,fn in [("under_4m",lambda d:d<4),("at_least_4m",lambda d:d>=4)]:
        group=[r for r in rs if fn(r["gap"])]
        counts[key]=dict(receipts=len(group),outcomes=dict(Counter(r["ending"] for r in group)))
    save(OUT/"native-receipts.json",dict(matches=len(jobs),counts=counts,receipts=rs))
    print(counts)


if __name__=="__main__":main()
