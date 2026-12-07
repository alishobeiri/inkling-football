"""Measure observed inward passes, nearby markers and goals in the same held-out games."""
import json
from math import dist
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_store import load_match,save


def metres(pos):
    return (54.4*pos[0],83.6*pos[1])


def distances(s,receiver):
    x,y=metres(s["theirs"][receiver])
    players={i:round(dist(metres(p),(x,y)),1) for i,p in enumerate(s["ours"]) if i and s["ours_active"][i]}
    i=min(players,key=players.get)
    return dict(nearest=i,nearest_m=players[i],controlled=s["active"],controlled_m=round(dist(metres(s["ours"][s["active"]]),(x,y)),1))


def scan(g,match):
    states=[r["state"] for r in g["decisions"]]+[g["final_state"]]
    goals=[];passes=[];last=None;phase=0
    for t,s in enumerate(states):
        if t and states[t-1]["score"][1]<s["score"][1]:
            goals.append(dict(match=match,tick=t,phase=phase))
        side,owner=s["possession"]
        if s["mode"]!="normal" or side==0 or t and s["score"]!=states[t-1]["score"]:
            phase=t;last=None
        elif side==1:
            if last is not None and t-last<=22:
                prev=states[last];player=prev["possession"][1]
                start=metres(prev["ball"]);end=metres(s["ball"])
                if player!=owner and start[0]<0 and end[0]<0 and abs(start[1])>=15 and abs(start[1])-abs(end[1])>=4:
                    passes.append(dict(match=match,phase=phase,release=last,receive=t,passer=player,receiver=owner,
                        start=start,end=end,at_release=distances(prev,owner),at_reception=distances(s,owner)))
            last=t
    for goal in goals:
        eligible=[i for i,p in enumerate(passes) if p["phase"]==goal["phase"] and 0<goal["tick"]-p["receive"]<=80]
        goal["inward_passes"]=[passes[i] for i in eligible]
    return goals,passes


if __name__=="__main__":
    run=Path(sys.argv[1]);out=run/"goal-review";out.mkdir(exist_ok=True)
    seeds=json.loads((run/"frozen.json").read_text())["seeds"]
    goals=[];passes=[]
    for n,seed in enumerate(seeds,1):
        g=load_match(run/f"match-{seed}.json");assert g["finished"] and g["frames"]==3001
        gs,ps=scan(g,n);assert len(gs)==g["score"][1]
        goals.extend(gs);passes.extend(ps)
    threats={(p["match"],p["receive"]) for g in goals for p in g["inward_passes"]}
    result=dict(criterion="Open-play transfer between distinct opponents, both touches in our half, release at least 15 m from pitch centre laterally, next opponent touch at least 4 m more central within 2.2 seconds without intervening recorded possession by Inkling. Count a goal within 8 seconds of that receipt and in the same opposing attack.",total_passes=len(passes),
        passes_followed_by_goal=len(threats),goals_with_pass=sum(bool(g["inward_passes"]) for g in goals),goals=goals)
    save(out/"inside-passes.json",result)
    print(result["total_passes"],len(threats),result["goals_with_pass"])
    for g in goals: print(g["match"],g["tick"],[(p["passer"],p["receiver"],p["at_release"],p["at_reception"]) for p in g["inward_passes"]])
