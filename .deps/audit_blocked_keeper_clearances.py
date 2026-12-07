"""Check whether native goalkeeper clearances hit a nearby opponent and lead directly to goals."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
import json

from match_store import load_match, save
from shot_preparation import metres
from trace_native_concessions import scan
from verify_restart_recipient import OUT,BASE,PARENT


def audit(path):
    g=load_match(path)
    rows=g["decisions"]+[dict(state=g["final_state"])]
    raw=scan((path,OUT/"full-contacts"))
    touches=raw["touches"];events=[]
    for i,touch in enumerate(touches):
        if (touch["team"],touch["shirt"],touch["type"])!=(0,0,"kicked") or touch["action"] not in ("high pass","long pass","short pass","shot"):
            continue
        tick=touch["tick"]
        if tick<0:
            continue
        s=rows[tick]["state"]
        if s["mode"]!="normal":
            continue
        block=None
        for e in touches[i+1:]:
            if e["tick"]>tick+2:
                break
            if e["team"]==1:
                z=rows[e["tick"]]["state"]
                gap=dist(metres(z["theirs"][e["shirt"]]),metres(z["ours"][0]))
                if gap<=4:
                    block=e
                break
        event=dict(seed=g["seed"],tick=tick,action=touch["action"],keeper_controlled=s["active"]==0,
                   depth_m=round(metres(s["ours"][0])[0]+54.4,1),block=bool(block))
        if block:
            end=min(len(rows),tick+42)
            for j in range(block["tick"]+1,end):
                z=rows[j]["state"]
                if z["score"]!=s["score"] or z["mode"]!="normal" or z["possession"][0]==0:
                    end=j+1
                    break
            event.update(opponent=block["shirt"],type=block["type"],
                         goal=rows[end-1]["state"]["score"][1]>s["score"][1],
                         last_shirt=s["active"],keeper_owner=s["possession"]==[0,0])
        events.append(event)
    return events


if __name__=="__main__":
    groups={"original":[p for stage in ("development","confirmation") for p in (BASE/stage/"danger_read").glob("match-*.json")],
            "independent":list((PARENT/"development/usual").glob("match-*.json"))}
    report={}
    for name,paths in groups.items():
        with ProcessPoolExecutor(max_workers=3) as pool:
            es=[e for batch in pool.map(audit,paths) for e in batch]
        blocked=[e for e in es if e["block"]]
        counts=dict(games=len(paths),open_play_kicks=len(es),blocks=len(blocked),goals=sum(e["goal"] for e in blocked),
                    block_actions=Counter(e["action"] for e in blocked),controlled_keeper=sum(e["keeper_controlled"] for e in blocked))
        report[name]=dict(stats=counts,blocked=blocked)
        print(name,counts,flush=True)
    save(OUT/"keeper-clearances.json",report)
