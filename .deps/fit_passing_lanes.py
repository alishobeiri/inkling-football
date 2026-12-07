"""Calibrate the probability of retaining a pass and of giving up a deep attack on separate matches."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss,roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from passing_lanes import predictors,forecasts,select
from match_store import save

OUT=ROOT/"runs/tinker-imitation/goal-tuned-pair-distillation/pass-outcomes"


def cases(seeds):
    deadline=time.monotonic()+7200
    for seed in seeds:
        path=OUT/f"seed-{seed}.json"
        while not path.is_file():
            if time.monotonic()>deadline:
                raise TimeoutError(f"Passing replays incomplete at {seed}")
            time.sleep(2)
        game=json.loads(path.read_text())
        assert game["seed"]==seed
        for c in game["cases"]:
            yield c


def arrays(rows):
    x,y=[],[]
    for c in rows:
        for plan in c["plans"]:
            r=c["outcomes"][plan["kick"]]
            x.append(predictors(plan))
            y.append([isinstance(r["first"],int),r["opponent_deep"]])
    return np.stack(x),np.asarray(y)


def totals(rows,policy=None):
    out=dict(positions=len(rows),passes_selected=0,next_teammate=0,deep_opponent=0,
             scored=0,conceded=0,clean_wins_at_end=0,possession_ticks=0)
    for c in rows:
        choice=policy(c) if policy else None
        key=choice[0]["kick"] if choice else "base"
        r=c["outcomes"][key];us,them=r["score"]
        out["passes_selected"]+=int(choice is not None)
        out["next_teammate"]+=isinstance(r["first"],int)
        out["deep_opponent"]+=int(r["opponent_deep"])
        out["possession_ticks"]+=r["us_in_possession_ticks"]
        out["scored"]+=us-c["score"][0]
        out["conceded"]+=them-c["score"][1]
        out["clean_wins_at_end"]+=int(us>them and them==0)
    return out


if __name__=="__main__":
    design=json.loads((OUT/"design.json").read_text())
    assert len(set(design["train"]+design["tune"]+design["test"]))==sum(len(design[k]) for k in ("train","tune","test"))
    tr=list(cases(design["train"]));va=list(cases(design["tune"]))
    x,y=arrays(tr);v,t=arrays(va)
    mean=x.mean(0);scale=np.maximum(.05,x.std(0))
    fits=[]
    for target in range(2):
        candidates=[]
        for strength in (.03,.2,1):
            model=LogisticRegression(C=strength,max_iter=800).fit((x-mean)/scale,y[:,target])
            loss=log_loss(t[:,target],model.predict_proba((v-mean)/scale)[:,1])
            candidates.append((loss,model))
        fits.append(min(candidates,key=lambda c:c[0])[1])
    model=dict(mean=mean,scale=scale,coef=np.stack([m.coef_[0] for m in fits]),intercept=np.array([m.intercept_[0] for m in fits]))
    target=OUT/"lanes.npz"
    np.savez_compressed(target,**model)
    def strategy(success,danger):
        return lambda c:select(c["plans"],model,success,danger)
    def quality(row):
        return (row["clean_wins_at_end"],-row["conceded"],row["scored"],-row["deep_opponent"],row["next_teammate"])
    screen=[]
    for success in (.45,.55,.65,.75):
        for danger in (.1,.2,.35):
            report=totals(va,strategy(success,danger))
            if report["passes_selected"]>=max(10,.06*len(va)):
                screen.append(dict(completion=success,risk=danger,**report))
    if not screen:
        raise ValueError("No passing policy reached the minimum number of development opportunities")
    chosen=max(screen,key=quality)
    cfg=dict(path=str(target.relative_to(ROOT)),sha256=sha256(target.read_bytes()).hexdigest(),
             completion=chosen["completion"],risk=chosen["risk"])
    save(OUT/"selection.json",dict(rule=cfg,tune=chosen,tune_baseline=totals(va),screen=screen))
    test=list(cases(design["test"]))
    tx,ty=arrays(test)
    preds=np.stack([forecasts(plan,model) for c in test for plan in c["plans"]])
    assert np.allclose(preds,np.stack([m.predict_proba((tx-mean)/scale)[:,1] for m in fits],axis=1))
    by_endpoint={}
    for col,name in enumerate(("next_teammate","deep_opponent")):
        by_endpoint[name]=dict(frequency=float(ty[:,col].mean()),brier=float(np.mean((preds[:,col]-ty[:,col])**2)),
            constant_brier=float(np.mean((y[:,col].mean()-ty[:,col])**2)),auc=float(roc_auc_score(ty[:,col],preds[:,col])))
    report=dict(training_positions=len(tr),validation_positions=len(va),holdout_positions=len(test),
                training_alternatives=len(x),holdout_alternatives=len(tx),forecast=by_endpoint,
                baseline=totals(test),selected=totals(test,strategy(cfg["completion"],cfg["risk"])))
    save(OUT/"held-out.json",report)
    print("Passing outcomes",report,flush=True)
