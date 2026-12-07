"""Learn how the value of a first touch changes with the challenger and available lane."""
from collections import Counter
from random import Random
import sys

import numpy as np

from compare_clean_defenses import frozen_json
from match_store import save
from play_crowded_warning import read
from replay_reception_speeds import OUT as DATA

OUT = DATA/"conditional-value"
ARMS = ("current","ease","knock")
OUTCOMES = ("gf","ga","lost","progress")
WEIGHTS = np.array([1.,-1.,-.25,.125])


def xrow(r):
    f=r["geometry"]
    return [f["depth"],f["gap"],f["speed"],f["projection"],f["lane"],
            f["gap"]*f["projection"],f["lane"]*f["projection"],float(f["head"]=="6")]


def load(group):
    assert (DATA/(group+".json")).exists()
    return [r for p in sorted((DATA/group).glob("seed-*.json")) for r in read(p)["records"]]


def fit(rs,l2):
    x=np.array([xrow(r) for r in rs])
    y=np.array([[[r["arms"][a][k] for k in OUTCOMES] for a in ARMS] for r in rs],dtype=float)
    delta=(y[:,1:]-y[:,:1])@WEIGHTS
    freq=Counter(r["seed"] for r in rs)
    w=np.array([1/freq[r["seed"]] for r in rs]);w*=len(w)/w.sum()
    mean=np.average(x,weights=w,axis=0);scale=np.maximum(.1,np.sqrt(np.average((x-mean)**2,weights=w,axis=0)))
    z=np.clip((x-mean)/scale,-3,3);bias=np.average(delta,weights=w,axis=0)
    coef=np.linalg.solve((z.T*w)@z+np.eye(x.shape[1])*l2,(z.T*w)@(delta-bias))
    return dict(mean=mean.tolist(),scale=scale.tolist(),coefficients=coef.tolist(),bias=bias.tolist())


def values(r,h):
    z=np.clip((xrow(r)-np.array(h["mean"]))/h["scale"],-3,3)
    return np.r_[0.,z@h["coefficients"]+h["bias"]]


def pick(r,h,cut):
    v=values(r,h)
    return ARMS[int(np.argmax(v))] if max(v)>cut else "current"


def score(rs,choose):
    delta=Counter();choices=Counter();by_seed={};total={a:Counter() for a in ("current","selected")}
    for r in rs:
        a=choose(r);choices[a]+=1
        base=r["arms"]["current"];alt=r["arms"][a]
        for name,v in (("current",base),("selected",alt)):
            total[name].update({k:int(v[k]) for k in (*OUTCOMES,"teammate")})
        dif=[int(alt[k])-int(base[k]) for k in OUTCOMES]
        delta.update(dict(zip(OUTCOMES,dif)));by_seed.setdefault(r["seed"],[]).append(float(dif@WEIGHTS))
    means=[sum(v)/len(v) for v in by_seed.values()]
    avg=sum(means)/len(means)
    passed=(len(rs)-choices["current"]>=8 and delta["ga"]<=0 and delta["gf"]-delta["ga"]>=0
            and delta["lost"]<=0 and avg>0 and (delta["ga"]<0 or delta["gf"]>delta["ga"] or delta["lost"]<0))
    rng=Random(4283)
    bootstrap=sorted(sum(rng.choices(means,k=len(means)))/len(means) for _ in range(2000))
    return dict(openings=len(rs),fixtures=len(means),actions=choices,totals=total,delta=delta,
                reward_per_fixture=avg,paired_interval=[bootstrap[49],bootstrap[1949]],passed=bool(passed))


def main(plan=False, fit_only=False):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(outcomes=list(OUTCOMES),reward=WEIGHTS.tolist(),
        design="Relative to the ordinary decision, predict paired fifteen-second goal difference minus 0.25 per own-half turnover and plus 0.125 per controlled eight-metre advance during the first five seconds. Use pressure direction, depth, forward room, running speed, and combinations of these observable features. Weight each training fixture equally. Select ridge penalties 10, 40 or 120 and advantage margins 0.00, 0.025 or 0.05 in a separate tuning set. Publish actual outcomes on two fixture holdouts. To advance on each holdout require at least eight changes, positive weighted reward, equal or fewer goals against and home turnovers, equal or higher goal difference, and at least one strictly improved goal or turnover metric. Check hosted button choices separately before prospective qualification."))
    if plan:return
    train,tune=load("train"),load("tune")
    candidates=[]
    for penalty in (10,40,120):
        h=fit(train,penalty)
        for cut in (0.,.025,.05):
            report=score(tune,lambda r:pick(r,h,cut))
            candidates.append((report["passed"],report["reward_per_fixture"],penalty,cut,h,report))
    ok,_,penalty,cut,h,report=max(candidates,key=lambda x:x[:4])
    frozen_json(OUT/"model.json",dict(head=h,margin=cut,penalty=penalty,passed=ok,tuning=report))
    if fit_only:
        print("Tuning",report,flush=True)
        return
    results={}
    for group in ("train","tune","held","replication"):
        rs=load(group)
        results[group]=dict(learned=score(rs,lambda r:pick(r,h,cut)),
                            release_always=score(rs,lambda r:"ease"),knock_always=score(rs,lambda r:"knock"))
        print(group,results[group]["learned"],flush=True)
    save(OUT/"results.json",results)


if __name__=="__main__":
    main("--plan" in sys.argv,"--fit-only" in sys.argv)
