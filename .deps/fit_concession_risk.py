"""Predict goals early enough to change a defensive briefing and test calibration on unseen seeds."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import random
import sys

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,brier_score_loss,roc_auc_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from concession_risk import features,predict
from match_store import load_match,save

RUN=ROOT/"runs/tinker-imitation"
OUT=RUN/"concession-risk"


def collect(task):
    seed,paths=task
    target=OUT/f"seed-{seed}.npz"
    if target.exists():
        return
    data={}
    for path in paths:
        g=load_match(path);rr=g["decisions"]
        assert g["finished"] and g["seed"]==seed and g["frames"]==len(rr)==3001
        score=np.asarray([r["state"]["score"] for r in rr]+[g["score"]])
        changed=np.flatnonzero(np.any(np.diff(score,axis=0),axis=1))+1
        for i in range(0,3001-80,6):
            f=features(rr[i]["state"])
            if f is None:
                continue
            j=np.searchsorted(changed,i,side="right")
            soon=j<len(changed) and changed[j]<=i+80
            y=bool(soon and changed[j]>=i+12 and score[changed[j],1]>score[i,1])
            # Multiple frozen policies often play the exact same opening.
            data[(i,f.tobytes(),y)]=(f,y)
    if not data:
        raise ValueError(f"No defensive states on seed {seed}")
    tmp=target.with_suffix(".pending.npz")
    np.savez_compressed(tmp,x=np.stack([f for f,y in data.values()]),y=np.array([y for f,y in data.values()]))
    tmp.replace(target)


def manifest():
    path=OUT/"design.json"
    if path.exists():
        return json.loads(path.read_text())
    grouped=defaultdict(list)
    qualification={s for p in (ROOT/"runs/staged-reliability").glob("*/*/frozen.json")
                   for s in json.loads(p.read_text())["seeds"]}
    for meta in sorted(RUN.rglob("settings.json")):
        m=json.loads(meta.read_text());fs=m.get("features",{})
        if (m["scenario"]!="11_vs_11_stochastic" or m.get("render") or m["interval"]!=1 or
            m["view"]!=12 or "demonstration_scout" not in fs):
            continue
        matches=list(meta.parent.glob("match-*.json"))
        if len(matches)<20:
            continue
        for p in sorted(matches):
            seed=int(p.stem.split("-")[-1])
            if seed<6200 and seed not in qualification:
                grouped[seed].append(str(p.relative_to(ROOT)))
    seeds=sorted(grouped)
    random.Random(7931).shuffle(seeds)
    n=len(seeds)
    d=dict(paths=grouped,train=seeds[:int(.65*n)],tune=seeds[int(.65*n):int(.81*n)],test=seeds[int(.81*n):],
           target="Next score is an opponent goal in 1.2 to 8 simulated seconds. Full matches split by seed. Exclude qualification seeds.")
    save(path,d)
    return d


def load(seeds):
    parts=[]
    for s in seeds:
        with np.load(OUT/f"seed-{s}.npz") as d:
            parts.append((d["x"],d["y"]))
    return tuple(np.concatenate(a) for a in zip(*parts))


def portable(model,x):
    trees=[e[0].tree_ for e in model.estimators_]
    w=max(t.node_count for t in trees)
    values={}
    for name,attribute in (("feature","feature"),("threshold","threshold"),("left","children_left"),
                           ("right","children_right"),("value","value")):
        dtype=np.int64 if name in ("feature","left","right") else np.float64
        table=np.zeros((len(trees),w),dtype=dtype)
        for i,t in enumerate(trees):
            a=getattr(t,attribute).reshape(-1).copy()
            if name in ("left","right"):
                a=np.where(a<0,np.arange(t.node_count),a)
            if name=="feature":
                a=np.maximum(a,0)
            table[i,:len(a)]=a
        values[name]=table
    values.update(rate=model.learning_rate,depth=max(t.max_depth for t in trees),bias=float(model._raw_predict_init(x[:1])[0,0]))
    return values


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    d=manifest()
    jobs=[(int(s),[ROOT/p for p in paths]) for s,paths in d["paths"].items()]
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(collect,jobs))
    x,y=load(d["train"]);v,t=load(d["tune"]);test,label=load(d["test"])
    geo=[0,1,2,7]
    simple=LogisticRegression(max_iter=700).fit(x[:,geo],y)
    candidates=[]
    for depth in (2,3):
        model=GradientBoostingClassifier(n_estimators=65,learning_rate=.08,max_depth=depth,min_samples_leaf=50,
                   random_state=7141,subsample=.8).fit(x,y)
        candidates.append((brier_score_loss(t,model.predict_proba(v)[:,1]),model))
    model=min(candidates,key=lambda v:v[0])[1]
    portable_model=portable(model,x)
    pv=predict(v,portable_model);ptest=predict(test,portable_model)
    assert np.allclose(ptest,model.predict_proba(test)[:,1],atol=1e-7)
    target=OUT/"risk.npz";np.savez_compressed(target,**portable_model)
    cfg=dict(path=str(target.relative_to(ROOT)),sha256=sha256(target.read_bytes()).hexdigest(),
             thresholds={str(q):float(np.quantile(pv,q)) for q in (.80,.90,.96)})
    save(OUT/"model.json",cfg)
    def metrics(p):
        return dict(average_precision=float(average_precision_score(label,p)),brier=float(brier_score_loss(label,p)),auc=float(roc_auc_score(label,p)))
    bands={}
    for q,th in cfg["thresholds"].items():
        mask=ptest>=th
        bands[q]=dict(fraction=float(mask.mean()),actual_risk=float(label[mask].mean()),
                      recall=float(label[mask].sum()/label.sum()))
    report=dict(training_seeds=len(d["train"]),validation_seeds=len(d["tune"]),test_seeds=len(d["test"]),
                training_rows=len(x),test_rows=len(test),positive_test_rows=int(label.sum()),
                average_risk=float(label.mean()),geometry=metrics(simple.predict_proba(test[:,geo])[:,1]),
                field=metrics(ptest),bands=bands)
    save(OUT/"held-out.json",report)
    print(report,flush=True)
