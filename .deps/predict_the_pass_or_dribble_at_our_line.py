"""Estimate what a Hard opponent does before an isolated defender decides how to protect the back line."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist,hypot
from pathlib import Path

import numpy as np

from compare_clean_defenses import frozen_json
from fit_clean_win_value import fit,probability
from fit_crowded_regain_warning import fixtures as earlier
from hard_evals import check,read,signature
from match_store import load_match,save
from read_our_defensive_offside_line import OUT as LINE,openings
from replay_box_entry_choices import fixtures
from short_pass_projection import projected
from shot_preparation import M,metres
from wing_outlet_context import clearance


OUT=LINE/"pass-or-dribble-forecast"
CLASSES=("runner","dribble","other")
BASE=4


def features(s,a):
    ball,runner,me=a["ball"],a["target"],a["me"]
    spread=1 if runner[1]>=ball[1] else -1
    x=[M+ball[0],abs(ball[1]),dist(runner,ball),a["gap_to_ball"]]
    x+= [a["space"],a["runner_onside"],a["gap_to_runner"],me[0]-ball[0],
         (me[1]-ball[1])*spread,runner[0]-ball[0],(runner[1]-ball[1])*spread]
    c,r,n=a["carrier"],a["runner"],a["defender"]
    sx,sy=metres(s["ball_direction"])
    x += [sx,sy*spread,s["ball"][2],float(n in (1,2,3,4)),float("sprint" in s["sticky"])]
    for team,j in (("theirs",c),("theirs",r),("ours",n),("ours",a["anchor"])):
        dx,dy=metres(s[team+"_direction"][j])
        x += [dx,dy*spread,hypot(dx,dy)]
    others=[j for j,on in enumerate(s["ours_active"]) if j not in (n,0) and on]
    for t in (0,4):
        car=projected(s,"theirs",c,t);rec=projected(s,"theirs",r,t)
        defender=projected(s,"ours",n,t);helpers=[projected(s,"ours",j,t) for j in others]
        x+=[min(dist(car,q) for q in helpers),min(dist(rec,q) for q in helpers),
            clearance(car,rec,[*helpers,defender]),dist(car,defender),dist(rec,defender),
            rec[0]-car[0],abs(rec[1]-car[1])]
    return x


def label(start,future,a):
    secured=0
    for s in future[:40]:
        if s["mode"]!="normal" or s["score"]!=start["score"]:
            break
        team,j=s["possession"]
        secured=secured+1 if team==0 else 0
        if secured>=3:
            break
        if team!=1:
            continue
        if j==a["runner"]:
            return "runner"
        if j!=a["carrier"]:
            break
        if metres(s["ball"])[0]<a["line"]-1:
            return "dribble"
    return "other"


def extract(job):
    group,p=job
    dest=OUT/group/p.name
    stamp=signature(p)
    if dest.exists():
        data=read(dest)
        check(data["source"]==stamp,"Different defensive-line training match")
        return data["rows"]
    g=load_match(p);rs=g["decisions"]
    check(g["finished"] and len(rs)==3001 and read(p.parent/"settings.json")["scenario"]=="11_vs_11_hard_stochastic",
          "Expected a complete Hard fixture")
    states=[r["state"] for r in rs]
    rows=[dict(seed=g["seed"],tick=t,x=features(states[t],a),outcome=label(states[t],states[t+1:t+41],a))
          for t,a in openings(rs)]
    save(dest,dict(rows=rows,source=stamp))
    return rows


def probs(x,heads):
    values=np.stack([probability(x,h) for h in heads],axis=-1)
    return values/values.sum(axis=-1,keepdims=True)


def score(p,y):
    one=np.eye(len(CLASSES))[y]
    return dict(n=len(y),brier=float(np.square(one-p).sum(axis=1).mean()),
                log_loss=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-8)).mean()),
                actual=np.bincount(y,minlength=3).tolist(),mean_forecast=p.mean(axis=0).tolist(),
                likely_runner=sum((p[:,0]>p[:,1]).tolist()),correct_runner_or_dribble=int(
                    ((y<2)&(p[:,:2].argmax(axis=1)==y)).sum()))


def main():
    old=earlier();cur=fixtures()
    groups=dict(train=old["train"],tune=old["tune"],older_test=old["held"],public=cur["public"],archived=cur["archived"])
    names=[p.name for ps in groups.values() for p in ps]
    check(len(names)==len(set(names))==340,"Overlapping pass-or-dribble games")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),line=signature(LINE/"design.json"),
        fixtures={k:[p.name for p in ps] for k,ps in groups.items()},classes=list(CLASSES),
        method="At the pre-pass line opening, estimate the first of three events within four seconds: "
        "the named runner gains possession, the initial carrier gets a metre through the initial offside line, "
        "or something else happens first. End at another opponent receiver, settled recovery, restart or score. "
        "Train on 120 full Hard games, select penalties by Brier score on 40 disjoint games. On an earlier 80, "
        "and the current 40+60, require better Brier than both base rates and ball location plus carrier and "
        "receiver distance in every group. Report log loss separately. These forecasts describe play under the "
        "recorded policy. They are not estimates of a proposed action's causal effect."))
    pools={};models={};reports={}
    for group,paths in groups.items():
        (OUT/group).mkdir(exist_ok=True)
        with ProcessPoolExecutor(3) as pool:
            rows=[r for batch in pool.map(extract,[(group,p) for p in paths]) for r in batch]
        x=np.array([r["x"] for r in rows]);y=np.array([CLASSES.index(r["outcome"]) for r in rows])
        if group=="train":
            rates=(np.bincount(y,minlength=3)+1)/(len(y)+3)
            for k,dim in (("location",BASE),("movement",x.shape[1])):
                pools[k]=[[fit(x,(y==j).astype(int),dim,reg) for j in range(3)] for reg in (5,20,80,300)]
            continue
        if group=="tune":
            models={k:min(opts,key=lambda heads:score(probs(x,heads),y)["brier"]) for k,opts in pools.items()}
            frozen_json(OUT/"estimates.json",dict(rates=rates.tolist(),models=models))
        forecasts={"frequency":np.broadcast_to(rates,(len(x),3)),**{k:probs(x,h) for k,h in models.items()}}
        reports[group]={k:score(p,y) for k,p in forecasts.items()}
        m=reports[group]
        m["passes"]=m["movement"]["brier"]<min(m[k]["brier"] for k in ("frequency","location"))
        save(OUT/(group+"-report.json"),m)
        print(group,len(rows),Counter(r["outcome"] for r in rows),{k:v["brier"] for k,v in m.items() if isinstance(v,dict)},flush=True)
    save(OUT/"decision.json",dict(test_on_buttons=all(reports[g]["passes"] for g in ("older_test","public","archived"))))


if __name__=="__main__":
    main()
