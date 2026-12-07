"""Measure whether an attacking corner reaches our teammate or starts an opposition break."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from attacking_corner import options,our_corner
from audit_running_balls import fixtures
from branch_box_approach import OUT as BOX,groups
from match_store import load_match,save

OUT=BOX.parent/"attacking-corner"


def outcomes(rows,launch):
    score=rows[launch]["state"]["score"]
    first=None
    started=False
    entered=goal=our_shot=False
    for r in rows[launch:launch+221]:
        z=r["state"]
        if z["score"]!=score:
            goal=z["score"][1]>score[1] and started
            break
        if z["mode"]!="normal":
            break
        side,n=z["possession"]
        if first is None and side!=-1:
            first=(side,n)
        if side==1:
            started=True
            entered|=z["ball"][0]*54.4<=-37.9 and abs(z["ball"][1])*83.6<=20.16
        if started and side==0:
            break
        if not started and r.get("reply")=="s":
            our_shot=True
    final=rows[min(launch+220,len(rows)-1)]["state"]["score"]
    return dict(first=first,our_shot=our_shot,counter_box=entered,counter_goal=goal,
                gf=final[0]-score[0],ga=final[1]-score[1])


def sample(p):
    g=load_match(p)
    rows=g["decisions"]+[dict(state=g["final_state"])]
    events=[]
    for i in range(1,len(rows)-220):
        s=rows[i]["state"]
        if s["mode"]!="normal" or not our_corner(rows[i-1]["state"]):
            continue
        j=i-1
        while j>0 and our_corner(rows[j-1]["state"]):
            j-=1
        ks=[r["reply"] for r in rows[j:i] if r["reply"] in ("h","l","p","s")]
        events.append(dict(seed=g["seed"],start=j,launch=i,kick=ks[0] if ks else None,
                           **options(rows[j]["state"]),**outcomes(rows,i)))
    return events


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    for group,paths in (("development",fixtures()),("reserved",groups()["test"])):
        with ProcessPoolExecutor(max_workers=4) as pool:
            cases=[r for q in pool.map(sample,paths) for r in q]
        totals=Counter(matches=len(paths),corners=len(cases))
        for r in cases:
            totals.update(gf=r["gf"],ga=r["ga"],opponent_box=r["counter_box"],counter_goal=r["counter_goal"],
                first_ours=bool(r["first"] and r["first"][0]==0),first_theirs=bool(r["first"] and r["first"][0]==1),
                has_short=r["short"] is not None,has_box_target=r["target"] is not None)
        save(OUT/(group+"-audit.json"),dict(counts=totals,kicks=Counter(str(r["kick"]) for r in cases),cases=cases))
        print(group,totals,flush=True)
