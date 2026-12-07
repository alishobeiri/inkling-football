"""Trace the next possession after pressured receptions with a third player available."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from audit_running_balls import fixtures
from branch_box_approach import OUT as BOX, groups
from match_store import load_match,save
from receive_outlet import read

OUT = BOX.parent/"third-player-outlet"
HORIZON=120


def inspect(p):
    g=load_match(p)
    rows=g["decisions"]
    events=[]
    for i in range(1,len(rows)-HORIZON):
        cue=read(rows,i)
        if cue is None:
            continue
        s=rows[i]["state"]
        first=None
        time=None
        for j in range(i+1,i+41):
            z=rows[j]["state"]
            if z["score"]!=s["score"] or z["mode"]!="normal":
                first="stoppage"
            elif z["possession"][0]==1:
                first="lost"
            elif z["possession"][0]==0 and z["possession"][1]!=s["active"]:
                first="third" if z["possession"][1]==cue["receiver"] else "other teammate"
            if first:
                time=j-i
                break
        finish=rows[i+HORIZON]["state"]["score"]
        events.append(dict(seed=g["seed"],tick=i,first=first,ticks=time,opening=rows[i]["reply"],
                           ga=finish[1]-s["score"][1],gf=finish[0]-s["score"][0],**cue))
    return events


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    for name,paths in (("archive",fixtures()),("reserved",groups()["test"])):
        with ProcessPoolExecutor(max_workers=4) as pool:
            events=[e for game in pool.map(inspect,paths) for e in game]
        stats=Counter(ga=sum(e["ga"] for e in events),gf=sum(e["gf"] for e in events),
                      openings=len(events),matches=len(paths))
        print(name,stats,Counter(e["first"] for e in events),flush=True)
        save(OUT/(name+"-audit.json"),dict(counts=stats,first_touches=Counter(str(e["first"]) for e in events),events=events))
