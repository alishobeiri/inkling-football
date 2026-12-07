"""Check if a receiver forecast can distinguish opposing first touches from balls our defenders win."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from fit_restart_reception import ROOT,OUT,extract,arrays
from match_store import save


def run():
    d=json.loads((OUT/"design.json").read_text())
    with ProcessPoolExecutor(max_workers=4) as pool:
        groups={k:list(pool.map(extract,[ROOT/p for p in d[k]])) for k in ("train","test")}
    x,_,h,s=arrays(groups["train"])
    mu=np.average(x,axis=0,weights=h);scale=np.sqrt(np.average((x-mu)**2,axis=0,weights=h)).clip(.1)
    def transform(x):return np.column_stack((np.ones(len(x)),((x-mu)/scale).clip(-6,6)))
    a=transform(x);coef=np.zeros(a.shape[1])
    reg=np.diag([.001]+[3]*(len(coef)-1))
    for _ in range(20):
        prob=1/(1+np.exp(np.clip(-(a@coef),-30,30)))
        grad=a.T@(h*(prob-s))+reg@coef
        hessian=a.T@((h*prob*(1-prob))[:,None]*a)+reg
        delta=np.linalg.solve(hessian,grad);coef-=delta
        if max(abs(delta))<1e-6:break
    prior=np.average(s,weights=h)
    report={}
    for k,games in groups.items():
        x,_,h,s=arrays(games);prob=1/(1+np.exp(np.clip(-(transform(x)@coef),-30,30)))
        # A free kick counts once. Record the first warning and whether the opponent actually won that ball.
        flags=[];targets=[];idx=0
        for game in games:
            for e in game:
                warnings=np.flatnonzero(prob[idx:idx+len(e)]>=.75)
                if len(warnings):flags.append(e[int(warnings[0])][2])
                targets.append(e[0][2]);idx+=len(e)
        report[k]=dict(matches=len(games),restarts=len(targets),opponent_receipts=int(sum(targets)),
             warnings=len(flags),opponent_receipts_when_warned=int(sum(flags)),
             brier=round(float(np.average((prob-s)**2,weights=h)),4),
             prior_brier=round(float(np.average((prior-s)**2,weights=h)),4))
    report["passed"]=report["test"]["brier"]<report["test"]["prior_brier"] and report["test"]["warnings"]>=10 and         report["test"]["opponent_receipts_when_warned"]>=.75*report["test"]["warnings"]
    save(OUT/"receiver-probability.json",dict(mean=mu.tolist(),scale=scale.tolist(),coef=coef.tolist()))
    save(OUT/"receiver-validation.json",report)
    print(report)
if __name__=="__main__":run()
