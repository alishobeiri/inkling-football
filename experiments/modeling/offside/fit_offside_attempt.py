"""Fit a shallow classifier to referee-confirmed sequences and select a warning threshold."""
from math import log
import json
from pathlib import Path
import sys
import numpy as np
from label_offside_attempts import OUT
from match_store import save
from offside_attempt import log_odds

def data(name):
    return json.loads((OUT/(name+"-passes.json")).read_text())["rows"]

def fit(x,y):
    bias=log(y.mean()/(1-y.mean()))
    logits=np.full(len(y),bias)
    model=dict(bias=bias,trees=[])
    bins=[np.unique(np.quantile(col,np.arange(.05,1,.05))) for col in x.T]
    def tree(indices,depth):
        g=grad[indices].sum();h=hess[indices].sum()
        leaf=.12*float(np.clip(g/(h+2),-2,2))
        if depth==0:return leaf
        best=.1;win=None
        for col,cuts in enumerate(bins):
            column=x[indices,col]
            for cut in cuts:
                left=column<=cut;n=left.sum()
                if n<22 or len(indices)-n<22:continue
                u=grad[indices[left]].sum();v=hess[indices[left]].sum()
                gain=u*u/(v+2)+(g-u)**2/(h-v+2)-g*g/(h+2)
                if gain>best:best=gain;win=(col,float(cut),left)
        if win is None:return leaf
        col,cut,left=win
        return [col,cut,tree(indices[left],depth-1),tree(indices[~left],depth-1)]
    for _ in range(45):
        p=1/(1+np.exp(-logits));grad=y-p;hess=p*(1-p)
        node=tree(np.arange(len(y)),2);model["trees"].append(node)
        logits+=np.array([log_odds(row,dict(bias=0,trees=[node])) for row in x])
    return model

def summary(rows,model,thresh):
    actual=np.array([r["offside"] for r in rows],bool)
    predicted=np.array([log_odds(r["x"],model)>=thresh for r in rows])
    n=int(predicted.sum());t=int((actual & predicted).sum())
    return dict(passes=len(rows),offsides=int(actual.sum()),warnings=n,correct=t,other_passes_warned=n-t,
                precision=t/max(1,n),recall=t/max(1,int(actual.sum())))
def metrics(rows,model,cut):
    return {k:summary([r for r in rows if k=="all" or r["level"]==k],model,cut) for k in ("all","hard","medium")}
def run(stage):
    path=OUT/"warning-model.json"
    if stage=="fit":
        train=data("train");tune=data("tune")
        model=fit(np.array([r["x"] for r in train]),np.array([r["offside"] for r in train],float))
        grid=[(p,log(p/(1-p))) for p in (.10,.15,.20,.25,.30,.35,.40,.45,.50,.55,.60,.65,.70)]
        trials=[(p,t,summary(tune,model,t)) for p,t in grid]
        choices=[v for v in trials if v[2]["precision"]>=.25 and v[2]["correct"]>=5]
        if not choices:
            save(OUT/"tuning.json",dict(candidates=trials,passed=False));print(trials);return
        _,cut,_=max(choices,key=lambda a:(a[2]["correct"],a[2]["precision"]))
        save(path,dict(model=model,cut=cut))
        scores=metrics(tune,model,cut);save(OUT/"tuning.json",dict(candidates=trials,passed=True,metrics=scores))
        print("tuning",scores)
    else:
        cfg=json.loads(path.read_text());s=metrics(data("reserve"),cfg["model"],cfg["cut"]);a=s["all"]
        passed=a["correct"]>=5 and a["precision"]>=.20 and a["recall"]>=.12
        save(OUT/"reserved-validation.json",dict(metrics=s,passed=passed))
        print("unseen",passed,s)
if __name__=="__main__":run(sys.argv[1])
