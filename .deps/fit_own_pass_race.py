"""Estimate which low own-half passes are at risk after the receiver becomes controlled."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np

from audit_own_half_losses import OUT as PROJECT
from branch_box_approach import groups
from match_store import load_match,save
from pass_reception_race import features,probability,race,source

OUT=PROJECT/"own-pass-in-flight"


def gather(path):
    game=load_match(path)
    rows=game["decisions"]
    results=[]
    for i in range(1,len(rows)-50):
        if source(rows,i) is None:
            continue
        s=rows[i]["state"]
        for r in rows[i+1:i+51]:
            z=r["state"]
            if z["score"]!=s["score"] or z["mode"]!="normal":
                break
            if z["possession"][0]!=-1:
                results.append((features(race(s)),int(z["possession"][0]==1)))
                break
    return results


def describe(p,y):
    flagged=p>=.5
    a,b=p[y.astype(bool)],p[~y.astype(bool)]
    auc=np.mean((a[:,None]>b).mean(axis=1)+.5*(a[:,None]==b).mean(axis=1))
    return dict(cases=len(y),opponent=int(y.sum()),flagged=int(flagged.sum()),
                opponent_when_flagged=int(y[flagged].sum()),brier=float(np.mean((p-y)**2)),auc=float(auc))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    pools=groups()
    split=dict(train=pools["train"][:64],test=pools["test"])
    save(OUT/"forecast-design.json",dict(seeds={k:[p.stem for p in v] for k,v in split.items()},
        definition="First controlled receiver on a moving low ball from our own-half pass. Predict the "
        "next team to register possession from pitch geometry at the decision. Exclude restarts and "
        "unresolved loose balls from the forecast. Test on separate complete matches. Minimum held-out "
        "AUC 0.65, Brier better than train prior, at least 25 flags and more than half lost."))
    with ProcessPoolExecutor(max_workers=3) as pool:
        data={k:[f for cases in pool.map(gather,v) for f in cases] for k,v in split.items()}
    x=np.array([a for a,b in data["train"]])
    y=np.array([b for a,b in data["train"]])
    mean=x.mean(axis=0)
    scale=np.maximum(x.std(axis=0),.05)
    design=np.column_stack((np.ones(len(x)),((x-mean)/scale).clip(-5,5)))
    w=np.zeros(design.shape[1])
    ridge=np.diag([0]+[6]*(len(w)-1))
    for _ in range(15):
        p=1/(1+np.exp(-(design@w).clip(-30,30)))
        delta=np.linalg.solve((design.T*(p*(1-p)))@design+ridge,design.T@(y-p)-ridge@w)
        w+=delta
        if np.max(np.abs(delta))<1e-6:
            break
    r={}
    for k,ds in data.items():
        z=np.array([a for a,b in ds])
        v=np.array([b for a,b in ds])
        p=1/(1+np.exp(-(w[0]+((z-mean)/scale).clip(-5,5)@w[1:]).clip(-30,30)))
        r[k]=dict(**describe(p,v),prior_brier=float(np.mean((v-y.mean())**2)))
    q=r["test"]
    approved=q["auc"]>=.65 and q["brier"]<q["prior_brier"] and q["flagged"]>=25 and q["opponent_when_flagged"]>q["flagged"]*.5
    cfg=dict(mean=mean.tolist(),scale=scale.tolist(),weights=w[1:].tolist(),bias=float(w[0]))
    save(OUT/"forecast.json",dict(metrics=r,config=cfg,usable=approved))
    print(r,approved)
