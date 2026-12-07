"""Estimate whether an own-half long-pass request will produce a pass before the opponent gets it."""
import json
from math import dist, hypot

import numpy as np

from compare_clean_defenses import frozen_json
from match_store import load_match, save
from shot_preparation import metres
from test_receipt_outlet_matches import STUDY


OUT=STUDY/"long-release"


def past_facts(rows,t):
    s=rows[t]["state"];n=s["active"]
    mx,my=metres(s["ours"][n]);bx,by=metres(s["ball"])
    vx,vy=metres(s["ours_direction"][n]);ux,uy=metres(s["ball_direction"])
    rivals=[(metres(p),metres(v)) for p,v,on in zip(s["theirs"],s["theirs_direction"],s["theirs_active"]) if on]
    gap=min(dist((bx,by),p) for p,_ in rivals)
    gap_soon=min(dist((mx+3*vx,my+3*vy),(x+3*dx,y+3*dy)) for (x,y),(dx,dy) in rivals)
    ticks=0
    for r in reversed(rows[max(0,t-15):t]):
        if r["state"]["possession"]!=[0,n] or r["state"]["mode"]!="normal":break
        ticks+=1
    v=hypot(vx,vy);length=max(.01,dist((mx,my),(bx,by)))
    approach=((bx-mx)*vx+(by-my)*vy)/(max(.06,v)*length)
    return [bx,abs(by),gap,gap_soon,gap_soon-gap,length,s["ball"][2],hypot(ux,uy),v,
            approach,ticks,int(rows[t]["reply"]=="h"),int("sprint" in s["sticky"])]


def fit(x,y,alpha):
    mean=x.mean(axis=0);scale=np.maximum(.12,x.std(axis=0))
    z=np.column_stack((np.ones(len(y)),np.clip((x-mean)/scale,-3,3)))
    w=np.zeros(z.shape[1]);penalty=np.diag([.01]+[alpha]*(len(w)-1))
    for _ in range(30):
        probs=1/(1+np.exp(-np.clip(z@w,-30,30)))
        step=np.linalg.solve(z.T@((probs*(1-probs))[:,None]*z)+penalty,z.T@(probs-y)+penalty@w)
        w-=step
        if np.max(np.abs(step))<1e-7:break
    return dict(weights=w.tolist(),mean=mean.tolist(),scale=scale.tolist())


def prob(x,m):
    z=np.clip((x-np.array(m["mean"]))/np.array(m["scale"]),-3,3)
    return 1/(1+np.exp(-np.clip(np.array(m["weights"])[0]+z@np.array(m["weights"])[1:],-30,30)))


if __name__=="__main__":
    frozen_json(OUT/"contact-fit-design.json",dict(method="Predict an actual pass kick by the original player before "
        "the opponent or a teammate takes the ball or play stops. Train on the first twenty known fixtures, choose a "
        "ridge penalty on three whole-match folds and use the out-of-fold lowest quartile to declare a low-release "
        "group. Freeze the fit and assess calibration on the other twenty. Only past observable positions, velocities, "
        "button and held sprint are available at decision time. Playback labels come from native ball contacts."))
    rs=json.loads((OUT/"result.json").read_text())["cases"]
    paths=[p for g in ("development","confirmation") for p in (STUDY/g/"learned").glob("match-*.json")]
    for p in paths:
        game=load_match(p);rows=game["decisions"]
        for r in rs:
            if r["seed"]==game["seed"]:r["x"]=past_facts(rows,r["tick"])
    seeds=np.array([r["seed"] for r in rs]);train=seeds<18865
    xs=np.array([r["x"] for r in rs]);ys=np.array([r["release"] is not None for r in rs],dtype=float)
    choices=[]
    for alpha in (8.,32.,96.):
        oof=np.zeros(sum(train))
        for fold in range(3):
            a=train&(seeds%3!=fold);b=train&(seeds%3==fold)
            oof[(seeds[train]%3)==fold]=prob(xs[b],fit(xs[a],ys[a],alpha))
        choices.append((np.mean((oof-ys[train])**2),alpha,oof))
    error,alpha,oof=min(choices,key=lambda it:it[0])
    fitted=fit(xs[train],ys[train],alpha);cut=float(np.quantile(oof,.25))
    pred=prob(xs[~train],fitted);naive=float(ys[train].mean())
    def summarize(y,p):
        low=p<=cut
        return dict(n=len(y),brier=float(np.mean((p-y)**2)),constant_brier=float(np.mean((naive-y)**2)),
                    low_n=int(sum(low)),low_actual=float(np.mean(y[low])),low_prediction=float(np.mean(p[low])),
                    rest_n=int(sum(~low)),rest_actual=float(np.mean(y[~low])),rest_prediction=float(np.mean(p[~low])))
    metrics=dict(training_oof=summarize(ys[train],oof),held=summarize(ys[~train],pred))
    held=metrics["held"]
    held_passed=held["brier"]<held["constant_brier"] and held["low_n"]>=15 and held["low_actual"]+.10<held["rest_actual"]
    folds=metrics["training_oof"]
    consistent=folds["low_actual"]<folds["rest_actual"] and folds["brier"]<folds["constant_brier"]
    usable=held_passed and consistent
    save(OUT/"contact-fit.json",dict(model=fitted,alpha=alpha,cutoff=cut,usable=usable,
         held_passed=held_passed,consistent_training_folds=consistent,metrics=metrics,
         training_oof=[dict(seed=r["seed"],tick=r["tick"],release=float(p)) for r,p in zip([r for r in rs if r["seed"]<18865],oof)],
         held=[dict(seed=r["seed"],tick=r["tick"],release=float(p)) for r,p in zip([r for r in rs if r["seed"]>=18865],pred)]))
    print(usable,metrics,flush=True)
