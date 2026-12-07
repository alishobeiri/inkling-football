"""Estimate the value of continuing the run or changing defender on a central receipt."""
from concurrent.futures import ProcessPoolExecutor
from math import dist, hypot
from pathlib import Path
import sys

from compare_clean_defenses import frozen_json
from hard_danger_receipt_evals import ARMS, fixture
from hard_danger_receipt_pack import STUDY
from hard_evals import TRIALS, check, read, signature, verified_game
from match_store import save
from short_pass_projection import UNIT, projected
from shot_preparation import M, metres
from test_switch_when_teammate_is_closer import sources


OUT = STUDY/"danger-receipts/keep-or-change"
FIXTURES = TRIALS/"defender-trailing-ball-v1/regain-sequences/current/learned-approach-warning/design.json"


def groups():
    fitted=read(FIXTURES)["fixtures"]
    result={k:list(map(Path,fitted[k])) for k in ("train","tune")}
    result.update(sources())
    seeds=[p.stem for paths in result.values() for p in paths]
    check(len(seeds)==len(set(seeds))==200,"Overlapping or incomplete sets")
    return result


def compute():
    fixtures=groups()
    OUT.mkdir(parents=True,exist_ok=True)
    frozen_json(OUT/"design.json",dict(fixtures={k:list(map(str,v)) for k,v in fixtures.items()},
        evaluator=signature(Path(fixture.__code__.co_filename)),method="Fit action-specific paired returns on eighty "
        "archived Hard fixtures. Choose smoothing on twenty. Evaluate on forty public and sixty other fixtures. "
        "At inference use visible positions and the proposed direction. Continue regular play whenever the model "
        "estimates no advantage to changing defender. Score goals prevented, goals introduced and secure regains."))
    with ProcessPoolExecutor(4) as pool:
        for name in ("train","tune"):
            dest=OUT/name
            dest.mkdir(exist_ok=True)
            records=list(pool.map(fixture,[(p.parent,int(p.stem[6:]),dest) for p in fixtures[name]]))
            print(name,len(records),sum(len(m["events"]) for m in records),flush=True)


def features(s,usual):
    n=s["active"]
    who=s["possession"][1]
    me=metres(s["ours"][n])
    rival=metres(s["theirs"][who])
    goal=(-M,0)
    others=[i for i,on in enumerate(s["ours_active"]) if i and i!=n and on]
    j=min(others,key=lambda i:dist(metres(s["ours"][i]), rival))
    ally=metres(s["ours"][j])
    axis=tuple((a-b)/max(.1,dist(goal,rival)) for a,b in zip(goal,rival))
    def mark(p):
        dx,dy=p[0]-rival[0],p[1]-rival[1]
        return [dist(p,rival),dx*axis[0]+dy*axis[1],abs(dx*axis[1]-dy*axis[0])]
    ahead=projected(s,"ours",n,4)
    arrival=projected(s,"theirs",who,4)
    heading=UNIT.get(usual,(0.,0.))
    move=tuple(a+b for a,b in zip(me,heading))
    return [dist(rival,goal),abs(rival[1]),*mark(me),*mark(ally),
            dist(ahead,arrival)-dist(me,rival),dist(move,rival)-dist(me,rival),
            mark(move)[1]-mark(me)[1],dist(arrival,goal)-dist(rival,goal)]


def dataset(name,paths):
    source={"public":STUDY/"danger-receipts/challenger","archived":STUDY/"danger-receipts/closer-teammate/archive-replays"}.get(name,OUT/name)
    result=[]
    for path in paths:
        seed=int(path.stem[6:])
        rec=read(source/path.name)
        check(rec["hashes"]["source"]==signature(path),"Stale match")
        if not rec["events"]:
            continue
        rows=verified_game(path.parent,seed)["decisions"]
        for e in rec["events"]:
            r=rows[e["tick"]]
            result.append(dict(seed=seed,tick=e["tick"],x=features(r["state"],r["reply"]),arms=e["arms"]))
    return result


def choose(rows, data, neighbors):
    import numpy as np
    x=np.asarray([r["x"] for r in rows])
    ref=np.asarray([r["x"] for r in data])
    mean=np.median(ref,axis=0)
    scale=(np.quantile(ref,.75,axis=0)-np.quantile(ref,.25,axis=0)).clip(.4)
    x=((x-mean)/scale).clip(-4,4)
    ref=((ref-mean)/scale).clip(-4,4)
    result=[]
    for point in x:
        gap=((ref-point)**2).mean(axis=1)**.5
        order=gap.argsort(kind="stable")[:neighbors]
        weights=1/(.5+gap[order])
        weights=weights/weights.sum()
        values=[]
        for key in ARMS:
            a=[data[i]["arms"][key] for i in order]
            values.append({name:float(weights@[float(v[name]) if name!="regain" else float(v[name] is not None) for v in a])
                           for name in ("conceded","scored","regain")})
        result.append(values)
    return result


def select(values, margin):
    # First experiment uses exactly one native input. Sticky press and release are two inputs.
    a,b=values[:2]
    def utility(v):
        return v["scored"]-v["conceded"]+.05*v["regain"]
    return "switch" if utility(b)-utility(a)>margin else "usual"


def summary(rows,choices):
    from collections import Counter
    acc=Counter()
    for row,k in zip(rows,choices,strict=True):
        a,b=row["arms"]["usual"],row["arms"][k]
        acc.update(cases=1,changed=k!="usual",before=a["conceded"],after=b["conceded"],
                   prevented=a["conceded"] and not b["conceded"],introduced=b["conceded"] and not a["conceded"],
                   original_regains=a["regain"] is not None,regains=b["regain"] is not None,
                   original_goals=a["scored"],goals=b["scored"])
    return dict(acc)


def fit():
    fixtures=groups()
    data=dataset("train",fixtures["train"])
    tuning=dataset("tune",fixtures["tune"])
    trials=[]
    for count in (12,24,48):
        predictions=choose(tuning,data,count)
        for threshold in (0,.025,.05,.1):
            result=summary(tuning,[select(v,threshold) for v in predictions])
            if result["changed"]>=3:
                trials.append((result["before"]-result["after"],result["regains"]-result["original_regains"],threshold,count))
    _,_,margin,neighbors=max(trials)
    frozen_json(OUT/"model.json",dict(neighbors=neighbors,margin=margin,examples=data))
    reports={}
    for name in ("tune","public","archived"):
        rows=tuning if name=="tune" else dataset(name,fixtures[name])
        values=choose(rows,data,neighbors)
        picks=[select(v,margin) for v in values]
        r=summary(rows,picks)
        r["passed"]=(r["changed"]>=3 and r["after"]<r["before"] and r["goals"]>=r["original_goals"]
                     and r["regains"]>=r["original_regains"])
        reports[name]=r
        save(OUT/(name+"-estimates.json"),[dict(seed=z["seed"],tick=z["tick"],estimate=v,choice=k) for z,v,k in zip(rows,values,picks)])
        print(name,r,flush=True)
    save(OUT/"results.json",dict(neighbors=neighbors,margin=margin,sets=reports,
                                 advance=all(reports[k]["passed"] for k in ("public","archived"))))


if __name__=="__main__":
    fit() if sys.argv[1:]==["fit"] else compute()
