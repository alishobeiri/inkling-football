"""Measure actual contact and recipient on named passes attempted in the independent hard games."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import time

from match_store import load_match,save
from outlet_pass_intent import release_target
from qualify_outlet_pass_memory import OUT,GROUPS
from trace_native_concessions import scan


def audit(path):
    g=load_match(path);rs=g["decisions"];events=[]
    named=[]
    for i,r in enumerate(rs[:-1]):
        tag=r.get("outlet_intent",{})
        if tag.get("stage")!="turn" or r["reply"]!=tag["move"]:continue
        nextrow=rs[i+1]
        if nextrow["reply"]!="p" or not release_target(nextrow["state"],r["state"],tag["aim"],tag["receiver"]):continue
        named.append((i,tag))
    if not named:return []
    native=scan((path,OUT/"native"))
    states=[r["state"] for r in rs]+[g["final_state"]]
    for t,tag in named:
        start=states[t];n=start["active"];end=min(t+40,len(states)-1);first=None
        for i in range(t+1,end+1):
            s=states[i];side,shirt=s["possession"]
            if s["score"]!=start["score"] or s["mode"]!="normal":end=i;break
            if side==1 or side==0 and shirt!=n:end=i;first=[side,shirt];break
        kick=next((d for d in native["touches"] if t+1<=d["tick"]<min(end,t+16) and d["team"]==0 and d["shirt"]==n
                   and d["type"]=="kicked" and d["action"] in ("short pass","long pass","high pass","header","shot")),None)
        native_target=kick["targets"][-1] if kick and kick.get("targets") else None
        events.append(dict(seed=g["seed"],tick=t,passer=n,intended=tag["receiver"],first_owner=first,
                           kick=kick["action"] if kick else None,native_target=native_target))
    return events


if __name__=="__main__":
    (OUT/"native").mkdir(exist_ok=True);pending={OUT/g/"memory"/f"match-{seed}.json" for g,seeds in GROUPS.items() for seed in seeds}
    events=[];deadline=time.monotonic()+2400
    with ProcessPoolExecutor(max_workers=2) as pool:
        while pending:
            ready=sorted(p for p in pending if p.exists())
            if ready:
                events.extend(r for rows in pool.map(audit,ready) for r in rows)
                pending.difference_update(ready)
            else:
                if time.monotonic()>deadline:raise TimeoutError("Missing full-match traces")
                time.sleep(4)
    c=Counter()
    for r in events:
        short=r["kick"]=="short pass";n=r["intended"]
        c.update(requests=1,actual_short=short,native_target=short and r["native_target"]==n,
                 intended_received=short and r["first_owner"]==[0,n],
                 teammate_received=short and r["first_owner"] is not None and r["first_owner"][0]==0)
    save(OUT/"live-contacts.json",dict(matches=sum(map(len,GROUPS.values())),summary=c,events=sorted(events,key=lambda r:(r["seed"],r["tick"]))))
    print(c,flush=True)
