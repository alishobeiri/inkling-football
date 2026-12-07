"""Count physical short passes and the next observed controlling player in the new hard games."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from time import monotonic,sleep
from functools import partial
import sys

from match_store import load_match,save
from test_scoreless_build_out import OUT,GROUPS
from trace_native_concessions import scan


def audit(job, root=OUT):
    group,arm,seed=job
    folder=root/group/arm
    path=folder/f"match-{seed}.json"
    native=folder/"native-touches"
    native.mkdir(exist_ok=True)
    data=scan((path,native))
    game=load_match(path)
    states=[r["state"] for r in game["decisions"]]+[game["final_state"]]
    records=[]
    kicks=[touch for touch in data["touches"] if touch["type"]=="kicked" and
           touch["action"] in ("short pass","long pass","high pass","header","shot")]
    for i,kick in enumerate(kicks):
        t=kick["tick"]
        if kick["team"] or kick["action"]!="short pass" or states[t]["mode"]!="normal":
            continue
        end=min(t+40,len(states)-1)
        if i+1<len(kicks):
            end=min(end,kicks[i+1]["tick"])
        receiver=None
        for j in range(t+1,end+1):
            state=states[j]
            if state["mode"]!="normal" or state["score"]!=states[t]["score"]:
                break
            side,shirt=state["possession"]
            if side==1 or (side==0 and shirt!=kick["shirt"]):
                receiver=[side,shirt]
                break
        records.append(dict(tick=t,passer=kick["shirt"],receiver=receiver))
    return dict(group=group,arm=arm,seed=seed,kicks=records)


if __name__=="__main__":
    root,cohorts=OUT,GROUPS
    if "--replication" in sys.argv:
        from replicate_scoreless_build_out import OUT as root, GROUPS as cohorts
    expected=[(g,a,s) for g,seeds in cohorts.items() for a in ("usual","build") for s in seeds]
    jobs=set(expected);deadline=monotonic()+3600;records=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        while jobs:
            ready=[j for j in sorted(jobs) if (root/j[0]/j[1]/f"match-{j[2]}.json").is_file()]
            if ready:
                records.extend(pool.map(partial(audit, root=root),ready))
                jobs.difference_update(ready)
            elif monotonic()>deadline:
                raise TimeoutError("Missing hard matches for pass-contact audit")
            else:
                sleep(4)
    assert len(records)==len(expected)
    counts={a:Counter() for a in ("usual","build")}
    for r in records:
        group=counts[r["arm"]]
        for k in r["kicks"]:
            group["native_short_kicks"]+=1
            if k["receiver"] is None:
                group["unresolved"]+=1
            elif k["receiver"][0]==0:
                group["observed_teammate"]+=1
            else:
                group["opponent_first"]+=1
    save(root/"native-short-passes.json",dict(counts=counts,records=records))
    print(dict(counts))
