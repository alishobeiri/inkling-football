"""Find actual same-team receptions in the opponent's scoring spells and their final shots."""
from collections import Counter
from math import dist
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from diagnose_frozen_difficulty import HARD,MEDIUM
from match_store import load_match,save
from tactical_context import xy

OUT=ROOT/"runs/hard-development/final-pass"
NEW=ROOT/"runs/hard-development/box-edge/development"

def meters(pos):
    return tuple(round(z*54.4,2) for z in xy(pos))


def possessions(g):
    rows=g["decisions"]+[dict(state=g["final_state"])]
    events=[]
    last=None
    for i,r in enumerate(rows):
        s=r["state"]
        if i and s["score"][1]>rows[i-1]["state"]["score"][1]:
            yield i,events
            last=None
            events=[]
        if s["mode"]!="normal" or s["possession"][0]==0:
            events=[]
            last=None
        elif s["possession"][0]==1:
            shirt=s["possession"][1]
            if last!=shirt:
                events.append([i,i,shirt])
            else:
                events[-1][1]=i
            last=shirt


def describe(g):
    rows=g["decisions"]
    for goal,events in possessions(g):
        spells=[]
        for t,end,n in events[-4:]:
            a,b=rows[t]["state"],rows[end]["state"]
            x,y=meters(a["ball"]);ex,ey=meters(b["ball"])
            x0,y0=meters(a["ours"][a["active"]]);own_dist=dist((x0,y0),(x,y))
            nearest=min(dist(meters(p),(x,y)) for j,(p,on) in enumerate(zip(a["ours"],a["ours_active"])) if j and on)
            v=meters(b["ball_direction"])
            spells.append(dict(first=t,last=end,n=n,start=[x,y],end=[ex,ey],active=a["active"],gap=round(own_dist,1),nearest=round(nearest,1),ball_velocity=v))
        yield dict(seed=g["seed"],tick=goal,spells=spells)


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    result={}
    for name,dirs in (("hard",(HARD,NEW/"hard/usual")),("medium",(MEDIUM,NEW/"medium/usual"))):
        cases=[e for d in dirs for p in sorted(d.glob("match-*.json")) for e in describe(load_match(p))]
        counts=Counter()
        for e in cases:
            ss=e["spells"];counts["goals"]+=1
            if not ss:continue
            counts["controlled"]+=1
            shot=ss[-1]
            counts["shot_inside_box"]+=shot["end"][0]<=-37.9 and abs(shot["end"][1])<=20.16
            if len(ss)<2:continue
            p=ss[-2];x,y=p["end"];rx,ry=shot["start"]
            counts["received_from_teammate"]+=1
            counts["inward_pass_last_5s"]+=(shot["first"]-p["last"]<=50 and abs(y)-abs(ry)>3 and x< -27 and rx < -30 and e["tick"]-shot["first"]<=50)
        result[name]=dict(counts=counts,cases=cases)
        print(name,counts,flush=True)
        if name=="hard":
            for e in cases:
                print(e["seed"],e["tick"]," / ".join(f'{s["n"]} {s["start"]} to {s["end"]} ({e["tick"]-s["first"]}t; @:{s["gap"]}m)' for s in e["spells"][-2:]),flush=True)
    save(OUT/"goal-receptions.json",result)

if __name__=="__main__":run()
