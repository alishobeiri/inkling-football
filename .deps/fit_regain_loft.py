"""Validate a first-touch loft preference on previously unseen expert-labelled medium matches."""
import json
from pathlib import Path
import numpy as np

from fit_own_pass_race import describe
from inspect_reference_regains import OUT as PROJECT
from match_store import load_match,save
from regain_loft import vector
from test_regain_distribution import read

OUT=PROJECT/"loft-preference"


def data(stage):
    ds=[]
    for p in sorted((PROJECT/stage).glob("match-*.json")):
        recorded=json.loads(p.read_text())
        game=load_match(Path(recorded["source"]))
        for r in recorded["records"]:
            ds.append((vector(game,r["tick"]),int(r["top"][0]["key"]=="h"),game["decisions"][r["tick"]]["reply"]=="h"))
    return np.array([x for x,_,_ in ds]),np.array([y for _,y,_ in ds]),np.array([k for _,_,k in ds])


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    save(OUT/"design.json",dict(method="Use the 16 development matches to learn when the reference requests "
         "a loft at a contested central regain. Features use only our current body and ball motion, the closest "
         "challenger, and the frozen scout's preferences. Test against actual reference choices on 40 other "
         "matches. Require at least 20 alerts at a fixed 55% probability, precision at least 55%, AUC at least "
         "0.68 and better Brier than training prevalence. Independently inspect matched replay outcomes for the "
         "expert's loft subset before offering it to the hosted player."))
    read(PROJECT/"confirmation-choices.json")
    x,y,_=data("development")
    mean=x.mean(axis=0)
    scale=np.maximum(x.std(axis=0),.05)
    A=np.column_stack((np.ones(len(x)),((x-mean)/scale).clip(-5,5)))
    w=np.zeros(A.shape[1])
    regularize=np.diag([0]+[8]*(len(w)-1))
    for _ in range(18):
        p=1/(1+np.exp(-(A@w).clip(-30,30)))
        delta=np.linalg.solve((A.T*(p*(1-p)))@A+regularize,A.T@(y-p)-regularize@w)
        w+=delta
        if np.max(np.abs(delta))<1e-6:
            break
    tx,ty,actual=data("confirmation")
    pr=1/(1+np.exp(-(w[0]+((tx-mean)/scale).clip(-5,5)@w[1:]).clip(-30,30)))
    flagged=pr>=.55
    metrics=describe(pr,ty)
    metrics["reference_lofts"]=metrics.pop("opponent")
    metrics["reference_lofts_at_50"]=metrics.pop("opponent_when_flagged")
    metrics["alerts_50"]=metrics.pop("flagged")
    metrics.update(alerts_55=int(flagged.sum()),lofts_at_55=int(ty[flagged].sum()),regular_already_lofts=int(actual[flagged].sum()),
                   prior_brier=float(np.mean((ty-y.mean())**2)))
    passed=(metrics["auc"]>=.68 and metrics["brier"]<metrics["prior_brier"] and
            flagged.sum()>=20 and ty[flagged].sum()>=.55*flagged.sum())
    cfg=dict(mean=mean.tolist(),scale=scale.tolist(),weights=w[1:].tolist(),bias=float(w[0]))
    save(OUT/"forecast.json",dict(metrics=metrics,config=cfg,usable=bool(passed)))
    print(metrics,bool(passed))
