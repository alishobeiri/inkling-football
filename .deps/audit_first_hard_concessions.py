"""Link the first goal conceded to physical touches and to the last spell of possession."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path

from collect_hard_defense_rl import OUT as RL,BASE
from match_store import load_match,save
from review_loft_concessions import origin
from shot_preparation import metres
from test_hard_comeback_rl import STUDY
from trace_native_concessions import scan

OUT=RL/"prevent-first-concession"


def folders():
    return {"recent":[STUDY/s/"trained" for s in ("first","second")],
            "earlier":[BASE,RL/"fresh/usual",RL/"confirmation/usual"]}


def describe(path):
    game=load_match(path)
    if not game["score"][1]:return
    rows=game["decisions"]+[dict(state=game["final_state"])]
    t=next(i for i,r in enumerate(rows) if r["state"]["score"][1]>0)
    o=origin(rows,t);end=o["tick"];state=rows[end]["state"];side,n=state["possession"]
    info=dict(seed=game["seed"],goal=t,origin=o,score_before=rows[t-1]["state"]["score"])
    trace=scan((path,OUT/"native"));touches=trace["touches"]
    near=[e for e in touches if end-20<=e["tick"]<min(t,end+30)]
    info["touches"]=near
    if o["kind"]!="own_half_turnover":return info
    first=end
    while first>0:
        z=rows[first-1]["state"]
        if z["mode"]!="normal" or z["score"]!=state["score"] or z["possession"]!=[0,n]:break
        first-=1
    prev=next((rows[j]["state"]["possession"] for j in range(first-1,max(-1,first-60),-1)
               if rows[j]["state"]["possession"][0]>=0),None)
    def detail(i):
        s=rows[i]["state"];me=metres(s["ours"][n]);v=metres(s["ours_direction"][n]);opps=[metres(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
        return dict(tick=i,active=s["active"],action=rows[i].get("action"),pos=[round(x,1) for x in me],
                    velocity=[round(x,2) for x in v],gap=round(min(dist(p,me) for p in opps),2))
    info.update(first=first,end=end,steps=end-first+1,detail=[detail(j) for j in range(max(0,first-3),end+1)],
                preceding_owner=prev)
    return info


if __name__=="__main__":
    (OUT/"native").mkdir(parents=True,exist_ok=True)
    for group,ds in folders().items():
        paths=[p for d in ds for p in sorted(d.glob("match-*.json"))]
        with ProcessPoolExecutor(max_workers=5) as pool:events=[e for e in pool.map(describe,paths) if e]
        save(OUT/(group+"-goals.json"),dict(matches=len(paths),events=events))
        print(group,len(events),Counter(o["origin"]["kind"] for o in events),flush=True)
