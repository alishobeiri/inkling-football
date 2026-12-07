"""Does knowing a receiver's individual skill improve two-second turnover estimates?"""
from concurrent.futures import ProcessPoolExecutor
import json
from math import dist, hypot
import sys

import numpy as np

from compare_clean_defenses import frozen_json
from compare_first_touch_race import OUT as RACE
from compare_regain_first_headings import OUT as FIRST
from compare_roster_passing import roster
from forecast_native_shots import fit, scores
from map_value_after_receiving import collect, games, OUT as RECEIPTS
from match_store import load_match, save
from player_pass_value import family
from short_pass_projection import projected
from shot_preparation import metres

OUT = RECEIPTS.parent / "turnover-after-receipt"
FAMILIES = ("keeper","centre back","fullback","central midfield","wide midfield","forward")


def split():
    held = {FIRST/"development/usual", FIRST/"confirmation/usual", RACE/"development/usual"}
    paths = games()
    return {"training":[p for p in paths if p.parent not in held], "test":[p for p in paths if p.parent in held]}


def design():
    OUT.mkdir(exist_ok=True)
    parts = split()
    assert [len(p) for p in parts.values()] == [160, 60]
    frozen_json(OUT / "design.json", dict(seeds={name:[p.stem for p in ps] for name,ps in parts.items()},
        method="Use every verified open-play pass reception in 220 full matches of the same medium policy. At the first controlled touch predict whether opponents control the ball or score in the next two seconds of uninterrupted normal play. Fit the same fixed regularized logistic regression with position, movements, space and role, then add pregame ball-control and short-pass ratings and their interactions with depth and pressure. Compare with adding within-role shirt identity. Estimate Brier loss and paired 95 percent intervals resampling held-out matches. Require the ratings to improve on the geometric and role baseline with the whole interval below zero before considering a pre-kick test. No information from play after receipt enters a forecast."))


def read(path):
    data=collect(path)
    g=load_match(path); rows=g["decisions"]
    result=[]
    for r in data["receipts"]:
        t,n=r["tick"],r["shirt"];s=rows[t]["state"]
        assert s["possession"]==[0,n] and s["mode"]=="normal"
        x,y=metres(s["ours"][n]); role=s["ours_roles"][n]
        assert abs(x-r["x"])<1e-8 and abs(y-r["y"])<1e-8
        opponents=[j for j,on in enumerate(s["theirs_active"]) if on]
        distance=min(dist((x,y),metres(s["theirs"][j])) for j in opponents)
        landing=projected(s,"ours",n,4)
        future_gap=min(dist(landing,projected(s,"theirs",j,4)) for j in opponents)
        d=x/54.4; width=abs(y)/34
        pressure=max(0., 1.-distance/6)
        v=metres(s["ours_direction"][n])
        base=[d,width,d*d,d*width,width*width,pressure,pressure*d,min(12.,distance)/6,
              min(12.,future_gap)/6,hypot(*v),s["ball"][2]]
        for f in FAMILIES:
            on=int(family(role)==f)
            base.extend((on,on*d,on*width,on*pressure))
        lost=0
        for following in rows[t+1:t+21]:
            z=following["state"]
            if z["score"]!=s["score"]:
                lost=int(z["score"][1]>s["score"][1])
                break
            if z["mode"]!="normal":
                break
            if z["possession"][0]==1:
                lost=1
                break
        result.append(dict(seed=g["seed"],shirt=n,role=role,team_roles=s["ours_roles"],x=base,
                           depth=d,pressure=pressure,loss=lost))
    return result


def matrix(data, mode, ratings):
    vectors=[]
    for r in data:
        v=r["x"].copy();n=r["shirt"]
        if mode=="ratings":
            for rating in ratings[n][:2]:
                a=(rating-75)/25
                v.extend([a,a*r["depth"],a*r["pressure"]])
        elif mode=="shirt":
            mates=[j for j,f in enumerate(r["team_roles"]) if f==r["role"]]
            for j in range(11):
                a=(float(j==n)-1/len(mates)) if len(mates)>1 and j in mates else 0.
                v.extend([a,a*r["depth"],a*r["pressure"]])
        vectors.append(v)
    return np.asarray(vectors)


def evaluate():
    design()
    d={}
    for k,ps in split().items():
        with ProcessPoolExecutor(max_workers=2) as pool:
            d[k]=[r for rs in pool.map(read,reversed(ps)) for r in rs]
    ratings=roster()
    truth={k:np.array([r["loss"] for r in data]) for k,data in d.items()}
    seeds=np.array([r["seed"] for r in d["test"]])
    pred={}
    for mode in ("geometry_role","ratings","shirt"):
        model=fit(matrix(d["training"],mode,ratings),truth["training"])
        pred[mode]=1/(1+np.exp(-scores(matrix(d["test"],mode,ratings),model)))
    loss={mode:(p-truth["test"])**2 for mode,p in pred.items()}
    by_game=sorted(set(seeds))
    rng=np.random.default_rng(832502)
    bootstrap=rng.integers(0,len(by_game),(5000,len(by_game)))
    report={}
    for mode,p in pred.items():
        diff=loss[mode]-loss["geometry_role"]
        groups=np.array([[diff[seeds==s].sum(),(seeds==s).sum()] for s in by_game])
        draws=groups[bootstrap].sum(axis=1)
        ci=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist()
        report[mode]=dict(brier=float(loss[mode].mean()),calibration_mean=float(p.mean()),
                          improvement_interval=ci,passed=ci[1]<0)
    save(OUT/"result.json",dict(training_receipts=len(d["training"]),test_receipts=len(d["test"]),
        heldout_turnovers=int(truth["test"].sum()),test_matches=len(by_game),scores=report))
    print(len(d["training"]),len(d["test"]),int(truth["test"].sum()),report,flush=True)


if __name__=="__main__":
    design() if sys.argv[1:2]==["design"] else evaluate()
