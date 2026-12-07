"""Find attacks where the opposing carrier gets around the keeper and an outfielder can cover."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import hypot

from audit_running_balls import fixtures
from branch_box_approach import OUT as BOX,groups
from match_store import load_match,save
from shooting_lane import metres

OUT=BOX.parent/"keeper-bypassed"


def geometry(s):
    side,carrier=s["possession"]
    n=s["active"]
    if s["mode"]!="normal" or side!=1 or not carrier or not n or s["ball"][2]>1.7:
        return None
    bx,by=metres(s["ball"])
    depth=54.4+bx
    if not 1.5<depth<28 or abs(by)>22:
        return None
    gx,gy=metres(s["ours"][0])
    if gx+54.4<4.5 or hypot(gx-bx,gy-by)<2.4:
        return None
    fraction=(bx-gx)/depth
    # At the keeper's depth, the two posts delimit the cone an outfielder may need to cover.
    within=max(0.,min(1.,fraction))
    centre=(1-within)*by
    outside=abs(gy-centre)-3.66*within
    if fraction>=0 and outside<1.25:
        return None
    px=-54.4+max(1.7,min(depth*.38,gx+54.4-2.,6.))
    opposite=-2.8 if gy>centre else 2.8
    py=by+(opposite-by)*(bx-px)/depth
    target=(px,py)
    positions=[(hypot(x-px,y-py),j) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"]))
               if j and on for x,y in [metres(p)]]
    my=next(d for d,idx in positions if idx==n)
    nearest,shirt=min(positions)
    return dict(depth=depth,keeper_depth=gx+54.4,beside=fraction>=0,gap=my,nearest=nearest,
                nearest_shirt=shirt,active=n,target=target)


def scan(p):
    game=load_match(p)
    rows=game["decisions"]+[dict(state=game["final_state"])]
    goals={}
    last=0
    events=[]
    for i in range(len(rows)-1):
        s=rows[i]["state"]
        if i and s["score"][1]>rows[i-1]["state"]["score"][1]:
            goals[i]=[]
        f=geometry(s)
        if f is None:
            if s["mode"]!="normal" or s["possession"][0]==0:
                last=-100
            continue
        opening=i-last>8
        last=i
        if not opening:
            continue
        linked=None
        for t in range(i+1,min(len(rows),i+101)):
            z=rows[t]["state"]
            if z["score"]!=s["score"]:
                linked=t if z["score"][1]>s["score"][1] else None
                break
            if z["mode"]!="normal" or z["possession"][0]==0:
                break
        events.append(dict(seed=game["seed"],tick=i,goal=linked,**f))
    return game["score"][1],events


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    for key,paths in (("archive",fixtures()),("reserved",groups()["test"])):
        all_events=[]
        ga=0
        with ProcessPoolExecutor(max_workers=4) as pool:
            for conceded,events in pool.map(scan,paths):
                ga+=conceded
                all_events.extend(events)
        summary={}
        for k,subset in (("all",all_events),("can_cover",[e for e in all_events if e["gap"]<=14 and e["gap"]<=e["nearest"]+4])):
            summary[k]=dict(openings=len(subset),distinct_goals=len({(e["seed"],e["goal"]) for e in subset if e["goal"]}))
        save(OUT/(key+".json"),dict(matches=len(paths),conceded=ga,summary=summary,events=all_events))
        print(key,ga,summary,flush=True)
