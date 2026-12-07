"""Test whether the need for goal-side cover is predictable before moving the defender."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np

from compare_clean_defenses import frozen_json
from fit_counterattack_actions import splits
from match_store import load_match,save
from observe_marked_restarts import covered
from restart_mark_risk import features,probability
from restart_mark_runner import intended
from restart_switch_choice import release
from verify_restart_recipient import OUT as STUDY,PARENT,BASE

OUT=STUDY/"risk-at-release"


def extract(path):
    g=load_match(path);rows=g["decisions"]
    flight=json.loads((PARENT/"flight-model.json").read_text())
    events=[]
    for start in range(1,len(rows)-81):
        if not release(rows,start) or rows[start]["state"]["ball_direction"][2]<=.4:
            continue
        f=features(rows,start,flight)
        if f is None:
            continue
        n=intended(rows,start,flight)
        current=rows[start]["state"]
        first=None
        for j in range(start+1,start+81):
            z=rows[j]["state"]
            if z["score"]!=current["score"] or z["mode"]!="normal":
                break
            if z["possession"][0]>=0:
                first=z
                break
        danger=first is not None and first["possession"]==[1,n] and not covered(first,n)
        events.append(dict(seed=g["seed"],tick=start,x=f,danger=danger,open_at_release=not covered(current,n)))
    return events


def fit(records,dimension):
    x=np.asarray([r["x"][:dimension] for r in records])
    y=np.array([r["danger"] for r in records],float)
    mean=x.mean(0);scale=x.std(0).clip(.1)
    a=np.column_stack((np.ones(len(x)),((x-mean)/scale).clip(-6,6)))
    coef=np.zeros(a.shape[1]);penalty=np.diag([.001]+[8]*dimension)
    for _ in range(25):
        prob=1/(1+np.exp(np.clip(-(a@coef),-30,30)))
        h=a.T@((prob*(1-prob))[:,None]*a)+penalty
        delta=np.linalg.solve(h,a.T@(prob-y)+penalty@coef)
        coef-=delta
        if max(abs(delta))<1e-6:
            break
    model=dict(mean=mean.tolist(),scale=scale.tolist(),coef=coef.tolist(),prior=float(y.mean()))
    model["cut"]=float(np.quantile(1/(1+np.exp(np.clip(-(a@coef),-30,30))),2/3))
    return model


def score(rs,model):
    risks=[probability(r["x"][:len(model["mean"])],model) for r in rs]
    flagged=[r for r,p in zip(rs,risks) if p>=model["cut"]]
    loss=np.mean([(r["danger"]-p)**2 for r,p in zip(rs,risks)])
    prior=np.mean([(r["danger"]-model["prior"])**2 for r in rs])
    return dict(kicks=len(rs),danger=sum(r["danger"] for r in rs),flags=len(flagged),
                true_flags=sum(r["danger"] for r in flagged),brier=float(loss),constant_brier=float(prior))


def useful(r):
    n,hits=r["flags"],r["true_flags"]
    return (r["brier"]<r["constant_brier"] and hits>=4 and hits>=.30*r["danger"] and
            hits/max(1,n)>=1.5*(r["danger"]-hits)/max(1,r["kicks"]-n))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    parts=splits()
    parts["current"]=[p for stage in ("development","confirmation") for p in (BASE/stage/"danger_read").glob("match-*.json")]
    parts["current"]+=sorted((PARENT/"development/usual").glob("match-*.json"))
    sets={k:parts[k] for k in ("train","validation","test","current")}
    assert sum(map(len,sets.values()))==len({p.name for ps in sets.values() for p in ps})
    frozen_json(OUT/"design.json",dict(seeds={k:[p.name for p in ps] for k,ps in sets.items()},method=
        "Predict from release geometry whether the first owner within eight seconds is the expected opponent "
        "without an outfielder 0–5 metres toward goal and within 2.5 metres laterally. Compare ball-only "
        "and defender geometry with one record per kick, fixed ridge 8 and the upper training third. "
        "Choose by Brier score on separate validation matches, requiring improvement over constant risk, "
        "at least four correct warnings, at least 30 percent recall, and 1.5 times the unflagged risk. "
        "Require the same on held-out archive games. Report transfer on the 60 current fixtures separately."))
    data={}
    for stage,paths in sets.items():
        with ProcessPoolExecutor(max_workers=3) as pool:
            data[stage]=[e for a in pool.map(extract,paths) for e in a]
        save(OUT/(stage+"-examples.json"),data[stage])
    models={k:fit(data["train"],dimension) for k,dimension in (("flight",6),("markers",16))}
    validation={k:score(data["validation"],m) for k,m in models.items()}
    name=min((k for k,r in validation.items() if useful(r)),key=lambda k:validation[k]["brier"],default=None)
    report=dict(validation=validation,selected=name)
    if name:
        model=models[name];held=score(data["test"],model);current=score(data["current"],model)
        report.update(test=held,current=current,passed=useful(held) and useful(current))
        save(OUT/"model.json",model)
    save(OUT/"results.json",report)
    print(report,flush=True)
