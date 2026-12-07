"""Fit a score-difference estimate from matched native defensive actions."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sys
import time

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from danger_outcome_context import option_features,recommend,value
from match_store import save

OUT=ROOT/"runs/tinker-imitation/concession-risk/danger-interventions"


def read(group):
    seeds=json.loads((OUT/"design.json").read_text())["seeds"][group]
    while not (OUT/f"{group}.json").is_file():time.sleep(3)
    out=[]
    for seed in seeds:
        data=json.loads((OUT/group/f"seed-{seed}.json").read_text())
        assert data["seed"]==seed and data["group"]==group
        for case in data["cases"]:
            assert case["kind"]=="clock sample"
            out.append(dict(case,seed=seed))
    return out


def arrays(cases):
    X=[];Y=[];W=[]
    for c in cases:
        u=c["usual"];base=c["outcomes"][u];others={k:r for k,r in c["outcomes"].items() if k!=u}
        for k,out in others.items():
            X.append(option_features(c["facts"],c["buttons"],u,k))
            Y.append(base["ga"]-out["ga"]+.5*(out["gf"]-base["gf"]))
            W.append(1/len(others))
    return np.asarray(X,np.float32),np.array(Y),np.array(W)


def export(model):
    trees=[]
    for est in model.estimators_[:,0]:
        t=est.tree_
        trees.append(dict(left=t.children_left.tolist(),right=t.children_right.tolist(),feature=t.feature.tolist(),
                          threshold=t.threshold.tolist(),value=t.value[:,0,0].tolist()))
    return dict(bias=float(model.init_.constant_.ravel()[0]),rate=model.learning_rate,trees=trees)


def assess(cases,model,cut):
    stats=Counter();units={}
    for c in cases:
        u=c["usual"];k=recommend(c["facts"],c["buttons"],u,model,cut) or u
        base=c["outcomes"][u];out=c["outcomes"][k]
        stats["positions"]+=1;stats["changed"]+=k!=u
        stats["usual_gf"]+=base["gf"];stats["usual_ga"]+=base["ga"]
        stats["alternative_gf"]+=out["gf"];stats["alternative_ga"]+=out["ga"]
        stats["prevented"]+=int(out["ga"]<base["ga"]);stats["introduced"]+=int(out["ga"]>base["ga"])
        bucket=units.setdefault(c["seed"],[0,0]);bucket[0]+=out["gf"]-base["gf"];bucket[1]+=base["ga"]-out["ga"]
    a=np.asarray(list(units.values()),float);rng=np.random.default_rng(97182)
    repl=a[rng.integers(0,len(a),size=(2000,len(a)))].sum(1)
    d=dict(stats);d["added_goals"]=int(a[:,0].sum());d["fewer_conceded"]=int(a[:,1].sum())
    d["seed_bootstrap_fewer_conceded_95"]=np.quantile(repl[:,1],[.025,.975]).tolist()
    return d


if __name__=="__main__":
    save(OUT/"learning-design.json",dict(depth=[1,2,3],cut=[.015,.035,.06,.10,.15],cadence=8,
       reward="Baseline goals conceded minus alternative goals conceded plus half of alternative goals scored minus baseline goals scored, over identical 12-second windows. Each position receives equal total training weight. Diagnostic positions excluded. Select on validation only. Evaluate once on separate 40 games. Then compare full on-policy matches if goals conceded improve and attack holds up."))
    train=read("training");tune=read("tuning");X,Y,W=arrays(train)
    models={};trials=[]
    for depth in (1,2,3):
        m=GradientBoostingRegressor(max_depth=depth,n_estimators=55,learning_rate=.06,
                                    min_samples_leaf=50,random_state=49051).fit(X,Y,sample_weight=W)
        model=export(m);models[depth]=model
        assert np.allclose(m.predict(X[:120]),[value(x,model) for x in X[:120]])
        for cut in (.015,.035,.06,.10,.15):
            r=assess(tune,model,cut);trials.append(dict(depth=depth,cut=cut,result=r))
    def rank(c):
        r=c["result"]
        return (r["changed"]>=8 and r["added_goals"]>=-1,r["fewer_conceded"]+.5*r["added_goals"],
                r["fewer_conceded"],-c["depth"],-r["changed"])
    best=max(trials,key=rank);model=models[best["depth"]]
    dest=OUT/"outcome-model.json";save(dest,model)
    cfg=dict(path=str(dest.relative_to(ROOT)),sha256=sha256(dest.read_bytes()).hexdigest(),cut=best["cut"],cadence=8)
    save(OUT/"model.json",cfg);save(OUT/"tuning-results.json",dict(positions=len(train),pairs=len(X),
         nonzero_pairs=int(np.count_nonzero(Y)),selected=best,trials=trials))
    test=assess(read("test"),model,best["cut"]);v=best["result"]
    passed=all(r["fewer_conceded"]>0 and r["added_goals"]>=-1 and r["changed"]>=8 for r in (v,test))
    save(OUT/"held-out.json",dict(tuning=v,test=test,advance_to_full_matches=passed))
    print("Tuning",v,"held out",test,"advance",passed,flush=True)
