"""Count actual shots and goals after a free kick reaches its intended opponent."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

from match_store import load_match, save
from observe_marked_restarts import covered
from verify_restart_recipient import OUT,BASE,PARENT


def events(job):
    group,path=job
    matches=json.loads((OUT/group/path.name).read_text())
    if not matches:
        return []
    g=load_match(path)
    rows=g["decisions"]+[dict(state=g["final_state"])]
    trace=json.loads((OUT/"full-contacts"/path.name).read_text())
    shots=[e["tick"] for e in trace["touches"] if e["team"]==1 and e["type"]=="kicked" and e["action"]=="shot"]
    cases=[]
    for m in matches:
        start=m["tick"]
        initial=rows[start]["state"]
        first=None
        for i in range(start,min(start+81,len(rows))):
            s=rows[i]["state"]
            if s["mode"]!="normal" or s["score"]!=initial["score"]:
                break
            if s["possession"][0]>=0:
                first=i
                break
        if first is None or rows[first]["state"]["possession"]!=[1,m["actual"]]:
            continue
        stopped=min(first+31,len(rows));goal=False
        for j in range(first+1,stopped):
            z=rows[j]["state"]
            if z["mode"]!="normal" or z["score"]!=initial["score"] or z["possession"][0]==0:
                stopped=j
                goal=z["score"][1]>initial["score"][1]
                break
        first_shot=next((k for k in shots if first-1<=k<min(stopped,first+30)),None)
        cases.append(dict(seed=g["seed"],release=start,first=first,runner=m["actual"],
                          marked=covered(rows[first]["state"],m["actual"]),
                          marked_half_second_before=covered(rows[max(start,first-5)]["state"],m["actual"]),
                          shot_delay=None if first_shot is None else max(0,first_shot-first),goal=goal))
    return cases


if __name__=="__main__":
    groups={"original-targets":[p for stage in ("development","confirmation") for p in (BASE/stage/"danger_read").glob("match-*.json")],
            "independent-targets":list((PARENT/"development/usual").glob("match-*.json"))}
    report={}
    for group,paths in groups.items():
        with ProcessPoolExecutor(max_workers=3) as pool:
            cases=[e for a in pool.map(events,[(group,p) for p in paths]) for e in a]
        counts={}
        for e in cases:
            key="covered" if e["marked"] else "uncovered"
            counts.setdefault(key,Counter()).update(receipts=1,shots_3s=e["shot_delay"] is not None,
                   shots_1s=e["shot_delay"] is not None and e["shot_delay"]<10,goals_3s=e["goal"])
        report[group]=dict(stats=counts,cases=cases)
        print(group,counts,flush=True)
    save(OUT/"shots-after-receipt.json",report)
