"""Fit a conservative first-button ranking to paired, closed-loop football outcomes."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np

from audit_new_qualifications import audit
from branch_exposed_recovery import OUT as BRANCHES
from match_store import save
from replay_scoring_regains import LATEST
from test_archived_tactics_together import acceptable
from test_exposed_recovery import play,SYSTEM
from test_restart_flight import qualification,twenty_clean_wins

OUT=BRANCHES/"estimate"
LABELS=("space","wing","loft","outlet")


def stage_data(stage,n):
    until=time.monotonic()+5400
    while len(list((BRANCHES/stage).glob("seed-*.json")))!=n:
        if time.monotonic()>until:
            raise TimeoutError(stage)
        time.sleep(4)
    return [r for p in sorted((BRANCHES/stage).glob("seed-*.json")) for r in json.loads(p.read_text())["records"]]


def value(o):
    return o["gf"]-2*o["ga"]-.20*o["box_after_loss"]+.12*o["exit"]


def fit(rows):
    x=np.asarray([r["features"] for r in rows],dtype=float)
    mean,scale=x.mean(axis=0),np.maximum(.1,x.std(axis=0))
    a=np.column_stack((np.ones(len(x)),((x-mean)/scale).clip(-3,3)))
    estimates={}
    for label in LABELS:
        ix=[i for i,r in enumerate(rows) if r["buttons"][label] is not None]
        target=np.array([value(rows[i]["outcomes"][rows[i]["buttons"][label]])-
                         value(rows[i]["outcomes"][rows[i]["buttons"]["usual"]]) for i in ix])
        d=a[ix]
        w=np.linalg.solve(d.T@d+np.diag([12]+[40]*len(mean)),d.T@target)
        estimates[label]=w.tolist()
    return dict(mean=mean.tolist(),scale=scale.tolist(),weights=estimates,threshold=.08)


def evaluate(rows,model):
    totals={s:Counter() for s in ("regular","learned",*LABELS)}
    offered=Counter()
    seed_blocks={}
    for r in rows:
        x=np.clip((r["features"]-np.asarray(model["mean"]))/model["scale"],-3,3)
        predictions=[(w[0]+x@w[1:],k) for k,w in model["weights"].items() if r["buttons"][k]]
        pred,best=max(predictions)
        selected=best if pred>=model["threshold"] else "usual"
        offered[selected]+=1
        for name,concept in (("regular","usual"),("learned",selected),*((k,k) for k in LABELS)):
            key=r["buttons"][concept] or r["buttons"]["usual"]
            o=r["outcomes"][key]
            stats=dict(cases=1,changed=key!=r["buttons"]["usual"],value=value(o),**{
                k:o[k] for k in ("gf","ga","goal_after_giveaway","box_after_loss","early_giveaway","exit")})
            totals[name].update(stats)
            if name in ("regular","learned"):
                seed_blocks.setdefault(r["seed"],{}).setdefault(name,Counter()).update(stats)
    names=("gf","ga","goal_after_giveaway","value")
    diff=np.array([[r["learned"][k]-r["regular"][k] for k in names] for r in seed_blocks.values()])
    rng=np.random.default_rng(14235)
    ci=np.percentile(diff[rng.integers(len(diff),size=(10000,len(diff)))].mean(axis=1),[2.5,97.5],axis=0)
    return dict(totals=totals,offers=offered,paired_change_per_match={
        k:dict(mean=float(diff[:,j].mean()),interval95=ci[:,j].tolist()) for j,k in enumerate(names)})


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    train=stage_data("training",44)
    model=fit(train)
    save(OUT/"frozen.json",dict(estimate=model,training=evaluate(train,model)))
    test=evaluate(stage_data("test",40),model)
    a,b=test["totals"]["learned"],test["totals"]["regular"]
    passed=(a["changed"]>0 and a["gf"]>=.9*b["gf"] and a["ga"]<=b["ga"] and
            a["goal_after_giveaway"]<=b["goal_after_giveaway"] and
            (a["ga"]<b["ga"] or a["goal_after_giveaway"]<b["goal_after_giveaway"]))
    save(OUT/"test.json",dict(**test,passed=passed))
    print("test",a,b,passed,flush=True)
    if not passed:
        save(OUT/"decision.json",dict(stopped="held-out action outcomes"))
    else:
        stages=dict(development=list(range(14235,14255)),confirmation=list(range(14255,14295)))
        save(OUT/"match-design.json",dict(seeds=stages,method="Present the outcome-ranked action only "
             "when it clears its frozen predicted advantage. Keep the original menu and let hosted Inkling "
             "select the button. Compare with the offside-aware player, apply the same full-match gates."))
        for stage,seeds in stages.items():
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs={m:pool.submit(play,stage,m,seeds,SYSTEM,OUT,model) for m in ("regular","learned")}
                a,b=jobs["learned"].result(),jobs["regular"].result()
            passed=(a["recoveries"]["shown"]>0 and acceptable(a,b) and
                    a["recoveries"]["goals_after_loss"]<=b["recoveries"]["goals_after_loss"])
            save(OUT/(stage+".json"),dict(learned=a,regular=b,passed=passed))
            print(stage,a,b,passed,flush=True)
            if not passed:
                save(OUT/"decision.json",dict(stopped=stage))
                break
        else:
            folder,result=qualification(OUT/"confirmation/learned","medium")
            audit(folder,LATEST,"paired-offside-player")
            save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
            if result["passed"] and twenty_clean_wins(result["scores"]):
                qualification(folder,"hard")
