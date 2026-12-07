"""Calibrate near-term goal probabilities on hard games separate from the first-touch study."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from fit_first_touch_danger import sources
from match_store import load_match,save
from receipt_field_value import features,scores
from test_receipt_outlet_matches import STUDY


def examples(path):
    g=load_match(path);rs=g["decisions"]+[dict(state=g["final_state"])]
    next_goal=len(rs);data=[]
    for i in range(len(rs)-2,-1,-1):
        s=rs[i]["state"]
        if rs[i+1]["state"]["score"]!=s["score"]:next_goal=i+1
        if i%12!=g["seed"]%12 or i+150>=len(rs):continue
        goals=[0,0] if next_goal>i+150 else [v-u for v,u in zip(rs[next_goal]["state"]["score"],s["score"])]
        data.append((features(s),goals))
    return (g["seed"],data)


def fit(data):
    x=np.array([a for a,_ in data]);y=np.array([b for _,b in data])
    mu=x.mean(0);scale=np.maximum(.05,x.std(0));z=np.column_stack([np.ones(len(x)),np.clip((x-mu)/scale,-4,4)])
    biases=[];weights=[]
    penalty=np.eye(z.shape[1])*18;penalty[0,0]=0
    for j in range(2):
        beta=np.zeros(z.shape[1]);p0=y[:,j].mean();beta[0]=np.log(p0/(1-p0))
        for _ in range(20):
            p=1/(1+np.exp(-np.clip(z@beta,-30,30)))
            change=np.linalg.solve(z.T@((p*(1-p))[:,None]*z)+penalty,z.T@(p-y[:,j])+penalty@beta)
            beta-=change
            if abs(change).max()<1e-6:break
        biases.append(beta[0]);weights.append(beta[1:].tolist())
    return dict(bias=biases,weights=weights,mean=mu.tolist(),scale=scale.tolist(),rates=y.mean(0).tolist())


if __name__=="__main__":
    paths=sources()
    with ProcessPoolExecutor(max_workers=3) as pool:groups=dict(pool.map(examples,paths))
    train=[r for seed,g in groups.items() if seed%4 for r in g];check=[r for seed,g in groups.items() if not seed%4 for r in g]
    model=fit(train)
    p=np.array([scores(x,model) for x,y in check]);y=np.array([y for x,y in check])
    baseline=np.mean((y-np.array(model["rates"]))**2,axis=0);actual=np.mean((y-p)**2,axis=0)
    report=dict(matches=len(groups),training_windows=len(train),check_windows=len(check),
                training_matches=sum(bool(k%4) for k in groups),reference_brier=baseline.tolist(),model_brier=actual.tolist(),
                usable=bool(np.all(actual<baseline)))
    save(STUDY/"field-value.json",dict(report=report,**model))
    print(report,flush=True)
