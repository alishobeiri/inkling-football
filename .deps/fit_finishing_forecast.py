"""Fit scoring forecasts on paired attacking replays, then evaluate on held-out matches."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from finishing_forecast import inputs, estimates
from match_store import save

family = ROOT/"runs/reliability/pressure-replays"
design = json.loads((family/"design.json").read_text())
plans = ("shoot", "drive", "base")


def cases(seeds):
    return [c for seed in seeds for c in
            json.loads((family/"shooting-branches"/f"seed-{seed}.json").read_text())["cases"]]


def fit(rows):
    raw = np.array([inputs(c["features"]) for c in rows])
    mean, scale = raw.mean(axis=0), np.maximum(raw.std(axis=0), .005)
    x = np.column_stack([np.ones(len(raw)), (raw-mean)/scale])
    model = dict(mean=mean.tolist(),scale=scale.tolist(),coefficients={})
    for plan in plans:
        labels = np.array([c["plans"][plan]["scored"]>0 for c in rows],float)
        coef = np.zeros(x.shape[1])
        prior = np.diag([.001]+[8.]*(x.shape[1]-1))
        for _ in range(30):
            p = 1/(1+np.exp(-np.clip(x@coef,-30,30)))
            step = np.linalg.solve(x.T@((p*(1-p))[:,None]*x)+prior, x.T@(labels-p)-prior@coef)
            coef += step
            if np.linalg.norm(step) < 1e-8:
                break
        model["coefficients"][plan] = coef.tolist()
    return model


def evaluate(rows, model, train):
    metrics = {}
    predictions = [estimates(c["features"],model) for c in rows]
    for plan in plans:
        y = np.array([float(c["plans"][plan]["scored"]>0) for c in rows])
        p = np.array([prob[plan] for prob in predictions])
        prior = np.mean([c["plans"][plan]["scored"]>0 for c in train])
        metrics[plan] = dict(goals=int(y.sum()), brier=float(np.mean((y-p)**2)),
                             constant_brier=float(np.mean((y-prior)**2)))
    picks = [max(p,key=p.get) for p in predictions]
    metrics["selected_plan_goals"] = sum(c["plans"][p]["scored"] for c,p in zip(rows,picks))
    metrics["original_goals"] = sum(c["plans"]["base"]["scored"] for c in rows)
    return dict(positions=len(rows),**metrics)


if __name__=="__main__":
    train = cases(design["training_seeds"])
    valid = cases(design["branch_validation_seeds"])
    model = fit(train)
    results = dict(model=model,training=evaluate(train,model,train),validation=evaluate(valid,model,train))
    save(family/"finishing-forecast.json",results)
    print(json.dumps(results["validation"]))
