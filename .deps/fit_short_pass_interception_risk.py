"""Test a small pass-risk estimate against the next physical touch on separate Hard fixtures."""
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
from time import sleep

import numpy as np

from compare_clean_defenses import frozen_json
from grade_the_safety_of_observed_outlets import OUT as LABELS
from hard_evals import check, read, signature, verified_game
from match_store import save
from passing_targets import held_key
from replay_box_entry_choices import fixtures
from short_pass_projection import projected
from shot_preparation import metres


OUT=LABELS/"interception-risk"


def features(s, shirt, changed_heading):
    origin=metres(s["ball"])
    target=projected(s,"ours",shirt,4)
    length=dist(origin,target)
    defenders=[projected(s,"theirs",i,2) for i,on in enumerate(s["theirs_active"]) if on]
    # Seconds from a defender's arrival to the ball's arrival. Negative means the defender can get there first.
    margins=[]
    for f in (.2,.4,.6,.8,1):
        point=[a+f*(b-a) for a,b in zip(origin,target)]
        defender_time=.2+min(dist(p,point) for p in defenders)/7
        ball_time=.2+f*length/16
        margins.append(defender_time-ball_time)
    return [min(margins),margins[-1],length,float(changed_heading)]


def dataset(job):
    path,events=job
    rows=verified_game(path.parent,int(path.stem[6:]))["decisions"]
    data=[]
    for e in events:
        if e["first"] not in ("teammate","opponent"):
            continue
        t=e["tick"]
        before,s=rows[t]["state"],rows[t+2]["state"]
        r=e["estimates"]["2"]
        data.append(dict(seed=e["seed"],tick=t,opponent=e["first"]=="opponent",crowded=not r["open"],
                         x=features(s,r["shirt"],held_key(s)!=held_key(before))))
    return data


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-30,30)))


def fit(rows):
    x=np.array([r["x"] for r in rows])
    y=np.array([r["opponent"] for r in rows])
    mean=x.mean(axis=0)
    scale=np.maximum(x.std(axis=0),.1)
    z=np.column_stack((np.ones(len(x)),np.clip((x-mean)/scale,-4,4)))
    penalty=np.diag([0.,.1,.1,.1,.1])
    w=np.zeros(z.shape[1])
    for _ in range(40):
        p=sigmoid(z@w)
        grad=z.T@(p-y)/len(y)+penalty@w
        if np.max(np.abs(grad))<1e-9:
            break
        w-=np.linalg.solve((z.T*(p*(1-p)))@z/len(y)+penalty,grad)
    check(np.max(np.abs(grad))<1e-8,"Interception fit did not converge")
    subsets=[[r for r in rows if r["crowded"]==v] for v in (False,True)]
    rates=[(1+sum(r["opponent"] for r in rs))/(len(rs)+2) for rs in [rows,*subsets]]
    return dict(mean=mean.tolist(),scale=scale.tolist(),w=w.tolist(),rates=rates)


def predict(m,r):
    x=np.clip((np.array(r["x"])-m["mean"])/m["scale"],-4,4)
    return [m["rates"][0],m["rates"][1+int(r["crowded"])],float(sigmoid(m["w"][0]+x@m["w"][1:]))]


def summary(rows,predictions):
    scores={}
    y=np.array([r["opponent"] for r in rows])
    for name,p in zip(("training_rate","lane_categories","arrival_model"),np.array(predictions).T):
        diff=p[y,None]-p[~y][None,:]
        scores[name]=dict(brier=float(np.mean((p-y)**2)),auc=float(np.mean((diff>0)+.5*(diff==0))),
                          average_risk=float(p.mean()))
    return dict(kicks=len(rows),opponent_touched_first=int(y.sum()),scores=scores)


def main():
    OUT.mkdir(exist_ok=True)
    groups=fixtures()
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),labels=signature(LABELS/"design.json"),
        method="Estimate the probability the first physical touch after a defensive short pass belongs to the "
               "opponent, conditional on a different player touching it. Use observations two ticks after the "
               "request. Fit on the 40 public fixtures with fixed ridge 0.1. Report leave-one-match-out estimates "
               "there; freeze once for the 60 separate archived fixtures. Compare Brier score and AUC to the "
               "public touch rate and the same clearance categories calibrated on the same training games. "
               "Advance to causal action tests only when both metrics beat both comparisons on the separate set."))
    result={}
    train_seeds=set()
    with ProcessPoolExecutor(2) as pool:
        for group in ("public","archived"):
            path=LABELS/(group+"-events.json")
            while not path.exists():
                sleep(15)
            observations=read(path)
            jobs=[(p,[e for e in observations if e["seed"]==int(p.stem[6:])]) for p in groups[group]]
            rows=[r for batch in pool.map(dataset,[j for j in jobs if j[1]]) for r in batch]
            seeds={r["seed"] for r in rows}
            if group=="public":
                train_seeds=seeds
                by_seed={s:fit([r for r in rows if r["seed"]!=s]) for s in seeds}
                predictions=[predict(by_seed[r["seed"]],r) for r in rows]
                frozen_json(OUT/"model.json",fit(rows))
            else:
                check(train_seeds.isdisjoint(seeds),"Interception training and evaluation overlap")
                model=read(OUT/"model.json")
                predictions=[predict(model,r) for r in rows]
            card=summary(rows,predictions)
            result[group]=card
            if group=="archived":
                a=card["scores"]["arrival_model"]
                card["passed"]=all(a["auc"]>v["auc"] and a["brier"]<v["brier"]
                                   for k,v in card["scores"].items() if k!="arrival_model")
            save(OUT/(group+"-predictions.json"),[dict(**r,probabilities=p) for r,p in zip(rows,predictions,strict=True)])
            save(OUT/"results.json",result)
            print(group,card,flush=True)


if __name__=="__main__":
    main()
