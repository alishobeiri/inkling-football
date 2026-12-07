"""Test the receiver's native pressure and movement buttons while an intercepted pass is still loose."""
from collections import Counter
import json
from pathlib import Path
import sys

from branch_runner_or_carrier import CACHE,LATEST,PARENT,ROOT,groups
from branch_return_run import collect
from evaluate_inkling import DecisionCache
from fit_own_pass_race import OUT as PROJECT
from match_store import save
from pass_reception_race import probability,race,source
from passing_targets import held_key
from replay_own_half_recovery import engine,SPAN
from tactical_context import xy
from test_central_regain import BASE

OUT=PROJECT/"native-receiver-buttons"
MODES=("usual","pressure","meet","release")


def receiver_points(g):
    cfg=json.loads((PROJECT/"forecast.json").read_text())["config"]
    rows=g["decisions"]
    found={}
    last=-SPAN
    for i in range(1,len(rows)-SPAN):
        if i-last<SPAN or source(rows,i) is None:
            continue
        f=race(rows[i]["state"])
        prob=probability(f,cfg)
        if prob>=.5 and "pressure" not in rows[i]["state"]["sticky"]:
            found[i]=dict(f,shirt=rows[i]["state"]["active"],prob=round(prob,3))
            last=i
    return found


def opening_button(mode,h,states,f):
    s=states[-1]
    if h>6:
        return None
    active=all(z["score"]==states[0]["score"] and z["mode"]=="normal" and z["possession"][0]==-1 and
               z["active"]==f["shirt"] for z in states)
    if mode=="pressure":
        if h==0:
            return "c"
        if "pressure" in s["sticky"]:
            return "5" if active and h<5 else "C"
    elif active and h<5:
        if mode=="release":
            return "x" if held_key(s) else "5"
        return race(s)["meet"]


def receiver_outcome(states,f):
    end=next((i for i,s in enumerate(states[1:51],1) if s["mode"]!="normal" or
             s["score"]!=states[0]["score"] or s["possession"][0]>=0),None)
    owned=(states[end]["possession"] if end is not None and states[end]["score"]==states[0]["score"]
           and states[end]["mode"]=="normal" else [-1,-1])
    box=False
    if owned[0]==1:
        for z in states[end:]:
            if z["score"]!=states[0]["score"] or z["mode"]!="normal" or z["possession"][0]==0:
                break
            x,y=xy(z["ball"])
            box|=z["possession"][0]==1 and x*54.4<=-37.9 and abs(y)*54.4<=20.16
    return dict(ours_first=owned[0]==0,controlled_first=owned==[0,f["shirt"]],theirs_first=owned[0]==1,
                box_on_first_attack=box,pressure_on=sum("pressure" in s["sticky"] for s in states[1:7]))


def run():
    OUT.mkdir(exist_ok=True)
    fresh=ROOT/"runs/staged-reliability/medium"
    split=groups()
    sets=dict(development=sorted(BASE.glob("match-*.json"))+split["train"][70:100],confirmation=(
        sorted((fresh/"20261203T002719905202Z").glob("match-*.json"))+sorted(LATEST.glob("match-*.json"))+
        sorted((fresh/"20261202T231144780513Z").glob("match-*.json"))))
    assert [len(p) for p in sets.values()]==[70,60]
    assert len({p.stem for files in sets.values() for p in files})==130
    save(OUT/"design.json",dict(seeds={k:[p.stem for p in v] for k,v in sets.items()},method=(
        "Take the first nonoverlapping loose-ball position after a switch to the receiver of our low pass, "
        "with at least 50% estimated interception risk. From that exact native snapshot compare actual play, "
        "native Pressure for at most half a second with release, running to the projected meeting point, "
        "and releasing directional input for the same interval. Stop the override on another switch or "
        "when a team controls the ball. Resume Inkling and count the next team to possess, opponent box "
        "entries on that attack, and both goals in fifteen seconds. Require more first possessions or "
        "fewer box entries without regression in either, no extra goals conceded and at least 90% of "
        "original goals scored. Repeat on sixty distinct matches.")))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    eligible=list(MODES[1:])
    try:
        for stage,paths in sets.items():
            cases=collect(paths,stage,cache,OUT,__file__)
            scores={m:Counter() for m in MODES}
            for r in cases:
                for m,v in r["outcomes"].items():
                    scores[m].update(cases=1,**v)
            assert scores["pressure"]["pressure_on"]>=len(cases)
            b=scores["usual"]
            eligible=[m for m in eligible if (a:=scores[m])["ours_first"]>=b["ours_first"] and
                      a["box_on_first_attack"]<=b["box_on_first_attack"] and a["ga"]<=b["ga"]
                      and a["gf"]>=.9*b["gf"] and (a["ours_first"]>b["ours_first"] or a["box_on_first_attack"]<b["box_on_first_attack"])]
            save(OUT/(stage+".json"),dict(scores=scores,eligible=eligible))
            print(stage,scores,eligible,flush=True)
            if not eligible:
                break
        save(OUT/"decision.json",dict(stage=stage,eligible=eligible))
    finally:
        cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],study="receiver")
    else:
        run()
