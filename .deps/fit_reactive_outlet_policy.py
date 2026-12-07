"""Fit incremental pass value on actual reactive continuations, with complete matches held out."""
from collections import Counter
import json
import time

import numpy as np

from collect_reactive_outlets import OUT as FORKS
from compare_clean_defenses import frozen_json
from match_store import save
from receipt_field_value import scores
from receipt_outlet import gain
from test_receipt_outlet_matches import STUDY


def shaped(arm,value):
    amounts=[]
    for v in arm["targets"].values():
        gf,ga=v["goals"]
        if v["features"] is not None and value["report"]["usable"]:
            cf,ca=scores(v["features"],value)
            amounts.append(cf-ca)
        else:amounts.append(gf-ga)
    return float(np.mean(amounts))+.09*arm["progress"]+.04*arm["outlet"]-.10*arm["own_half_loss"]


def fit(rs,alpha):
    x=np.array([r["x"] for r in rs]);y=np.array([r["reward"] for r in rs])
    by_seed=Counter(r["seed"] for r in rs)
    weights=np.array([1/by_seed[r["seed"]] for r in rs]);weights/=weights.mean()
    mu=np.average(x,weights=weights,axis=0)
    sd=np.maximum(.12,np.sqrt(np.average((x-mu)**2,weights=weights,axis=0)))
    z=np.clip((x-mu)/sd,-3,3)
    center=np.average(z,weights=weights,axis=0);bias=np.average(y,weights=weights)
    a=z-center
    coef=np.linalg.solve(a.T@(weights[:,None]*a)+alpha*np.eye(a.shape[1]),a.T@(weights*(y-bias)))
    return dict(bias=float(bias-center@coef),weights=coef.tolist(),mean=mu.tolist(),scale=sd.tolist())


def evaluate(predictions,cut):
    c=Counter()
    for r,estimate in predictions:
        c["n"]+=1
        if estimate<=cut:continue
        a,b=r["arms"]["pass"],r["arms"]["usual"]
        c.update(changed=1,goals_for=a["gf"]-b["gf"],goals_against=a["ga"]-b["ga"],
                 lost=int(a["own_half_loss"])-int(b["own_half_loss"]),passed=int(a["outlet"])-int(b["outlet"]),
                 progress=int(a["progress"])-int(b["progress"]),reward=r["reward"])
    return c


def records(group,value):
    paths=json.loads((FORKS/(group+"-design.json")).read_text())["matches"]
    rs=[]
    for path in paths:
        filename=path.rsplit("/",1)[-1].replace("match-","seed-")
        rs.extend(json.loads((FORKS/group/filename).read_text())["records"])
    for r in rs:r["reward"]=shaped(r["arms"]["pass"],value)-shaped(r["arms"]["usual"],value)
    return rs


def ready(group):
    p=FORKS/(group+"-design.json")
    return p.exists() and all((FORKS/group/str(n).rsplit("/",1)[-1].replace("match-","seed-")).exists()
                              for n in json.loads(p.read_text())["matches"])


if __name__=="__main__":
    frozen_json(STUDY/"fit-design.json",dict(method="Learn pass-minus-usual value using one-action simulator interventions "
        "with reactive Inkling continuations drawn without selection on outcomes. Average first-goal difference through 5, "
        "10 and 15 seconds with the independently fitted 15-second field value at each unresolved endpoint, then add 0.09 "
        "for eight metres of retained progress, 0.04 for a different teammate, minus 0.10 for an own-half loss in three seconds. "
        "Choose ridge penalty and offer cutoff on three whole-match folds from the sixty earlier games. Among configurations "
        "with at least 12 changes, prefer no extra goals conceded, then realized goal difference and then shaped return. "
        "Freeze the model before scoring the forty recent archived games and new full matches. Full matches determine selection."))
    while not ready("earlier") or not (STUDY/"field-value.json").exists():time.sleep(2)
    value=json.loads((STUDY/"field-value.json").read_text());earlier=records("earlier",value)
    options=[]
    for alpha in (50,200):
        predictions=[]
        for fold in range(3):
            model=fit([r for r in earlier if r["seed"]%3!=fold],alpha)
            predictions.extend((r,gain(r,model)) for r in earlier if r["seed"]%3==fold)
        for cut in (.015,.05,.10):
            stats=evaluate(predictions,cut)
            if stats["changed"]>=12:options.append(dict(alpha=alpha,cut=cut,stats=stats))
    if not options:raise ValueError("Insufficient out-of-fold exposure")
    def rank(p):
        c=p["stats"]
        return c["goals_against"]<=0,c["goals_for"]-c["goals_against"],c["reward"]
    selected=max(options,key=rank)
    model=fit(earlier,selected["alpha"])
    frozen_json(STUDY/"estimator.json",dict(variant="learned",model=model,cutoff=selected["cut"]))
    while not ready("recent"):time.sleep(2)
    recent=records("recent",value)
    check=evaluate([(r,gain(r,model)) for r in recent],selected["cut"])
    report=dict(crossfit=options,selected=selected,held_out=check,
                all_pass_held_out=evaluate([(r,1.) for r in recent],0))
    save(STUDY/"fit-results.json",report)
    print(selected,"held out",check,flush=True)
