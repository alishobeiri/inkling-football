"""Describe the last explicit CPU reception in a scoring possession and our cover at that moment."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist,hypot
import json
from probe_contested_outlet import BASE,OFFICIAL,ROOT
from match_store import load_match,save
from tactical_context import xy
OUT=ROOT/"runs/hard-development/final-reception"
def metric(v):return tuple(a*54.4 for a in xy(v))
def event(rows,a,release,receive,end):
    s=rows[receive]["state"];n=s["active"];runner=s["possession"][1]
    p=metric(s["theirs"][runner]);b=metric(rows[release]["state"]["ball"]);ball=metric(s["ball"])
    ours=[metric(x) for x in s["ours"]];others=[j for j,on in enumerate(s["ours_active"]) if j and on]
    nearest=min(others,key=lambda j:dist(ours[j],p))
    goal=(-54.4,0);m=ours[n];dv=metric(s["ours_direction"][n])
    return dict(kick=release,receive=receive,passer=a,runner=runner,active=n,nearest=nearest,nearest_gap=round(dist(ours[nearest],p),1),
        active_gap=round(dist(m,p),1),ball_x=ball[0],ball_y=ball[1],from_x=b[0],from_y=b[1],
        active_x=m[0],active_y=m[1],vx=dv[0],vy=dv[1],reply=rows[receive].get("reply"),flight=receive-release,
        length=round(dist(b,ball),1),to_goal=round(dist(goal,p),1),recv_to_goal=end-receive,goal_side=m[0]<p[0],
        goal_side_outfield=sum(ours[j][0]<p[0] and abs(ours[j][1]-p[1])<9 for j in others))
def fixture(item):
    level,path=item;g=load_match(path);rows=g["decisions"]+[dict(state=g["final_state"])]
    data=[];chain=[];transfers=[]
    for t,row in enumerate(rows):
        s=row["state"]
        if t and s["score"][1]>rows[t-1]["state"]["score"][1]:
            last=chain[-1] if chain else None;passing=transfers[-1] if transfers else None
            info=event(rows,*passing,t) if passing else None
            data.append(dict(level=level,seed=g["seed"],file=str(path),goal=t,explicit_owners=len(chain),pass_play=info,
                last_owner=last[0] if last else None,last_seen=t-last[2] if last else None))
        if (t and s["score"]!=rows[t-1]["state"]["score"]) or s["mode"]!="normal" or s["possession"][0]==0:
            chain=[];transfers=[]
        if s["mode"]!="normal" or s["possession"][0]!=1:continue
        n=s["possession"][1]
        if chain and chain[-1][0]==n:chain[-1][2]=t;continue
        if chain and 1<=t-chain[-1][2]<=45:transfers.append((chain[-1][0],chain[-1][2],t))
        else:transfers=[]
        chain.append([n,t,t])
    assert len(data)==g["score"][1]
    return data

def folders():
    yield "medium",OFFICIAL
    for l in ("medium","hard"):
        for stage in ("development","confirmation"):yield l,BASE/stage/l/"guard"
        for name in ("shorter-risk-window","onside-aim-through-contact","onside-aim-agreement"):
            yield l,BASE.parent/name/"development"/l/"usual"
def run():
    OUT.mkdir(exist_ok=True)
    paths=[];canonical=(OFFICIAL/"features.json").read_bytes();seen=set()
    for l,folder in folders():
        assert json.loads((folder/"features.json").read_bytes())==json.loads(canonical)
        for name in ("sampler-checkpoint.txt","tactics.txt"):assert (folder/name).read_bytes()==(OFFICIAL/name).read_bytes()
        for p in sorted(folder.glob("match-*.json")):
            assert (l,p.name) not in seen
            seen.add((l,p.name));paths.append((l,p))
    with ProcessPoolExecutor(max_workers=3) as pool:cases=[e for v in pool.map(fixture,paths) for e in v]
    stats={}
    for l in ("all","medium","hard"):
        cs=[e for e in cases if l=="all" or e["level"]==l]
        p=[e["pass_play"] for e in cs if e["pass_play"] is not None]
        stats[l]=dict(fixtures=sum(l=="all" or v==l for v,_ in paths),concessions=len(cs),no_explicit_opponent=sum(e["explicit_owners"]==0 for e in cs),
            final_transfer=len(p),within_50=sum(e["recv_to_goal"]<=50 for e in p),
            central_inside_25=sum(e["to_goal"]<=25 and abs(e["ball_y"])<=15 for e in p),active_nearest=sum(e["active"]==e["nearest"] for e in p),
            active_behind_runner=sum(not e["goal_side"] for e in p),no_close_cover=sum(e["goal_side_outfield"]==0 for e in p),
            short_flight=sum(e["flight"]<=7 for e in p),no_explicit_pass=len(cs)-len(p))
    save(OUT/"audit.json",dict(summary=stats,cases=cases));print(stats,flush=True)
if __name__=="__main__":run()
