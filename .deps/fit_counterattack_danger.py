"""Estimate early penalty-box danger following an attacking-half giveaway."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np

from compare_clean_defenses import frozen_json
from counterattack_opening import danger_features, opening, describe
from fit_counterattack_actions import OUT as STUDY, RECEIVER, splits
from match_store import load_match,save

OUT=STUDY/"danger"


def scan(path):
    rows=load_match(path)["decisions"]
    result=[]
    for i,r in enumerate(rows[:-150]):
        if r.get("target_comparison") or not opening(rows,i):
            continue
        s=r["state"];f=describe(s,r["reply"],RECEIVER)
        if not f:
            continue
        x=danger_features(s,f);box=goal=False
        for z in rows[i+1:i+151]:
            state=z["state"]
            if state["score"]!=s["score"]:
                goal=state["score"][1]>s["score"][1]
                break
            if state["mode"]!="normal" or state["possession"][0]==0:
                break
            if state["possession"][0]==1 and state["ball"][0]*54.4< -37.9 and abs(state["ball"][1]*83.6)<20.2:
                box=True
        result.append(dict(seed=int(path.stem[6:]),tick=i,x=x,box=int(box or goal),goal=int(goal)))
    return result


def probability(rows,model):
    x=np.asarray([r["x"][:model["size"]] for r in rows])
    z=np.clip((x-model["mean"])/model["scale"],-3,3)
    return 1/(1+np.exp(-np.clip(model["intercept"]+z@model["weights"],-30,30)))


def fit(rows,size):
    x=np.asarray([r["x"][:size] for r in rows]);y=np.asarray([r["box"] for r in rows])
    center=x.mean(0);scale=np.maximum(x.std(0),.1);z=np.clip((x-center)/scale,-3,3)
    a=np.column_stack((np.ones(len(z)),z));w=np.zeros(size+1)
    pen=np.diag([.01]+[8.]*size)
    for _ in range(30):
        p=1/(1+np.exp(-np.clip(a@w,-30,30)))
        step=np.linalg.solve(a.T@((p*(1-p))[:,None]*a)+pen,a.T@(y-p)-pen@w)
        w+=step
        if np.max(abs(step))<1e-6:
            break
    model=dict(size=size,mean=center.tolist(),scale=scale.tolist(),intercept=float(w[0]),weights=w[1:].tolist())
    model["threshold"]=float(np.quantile(probability(rows,model),.75))
    return model


def summary(rows,model):
    p=probability(rows,model);y=np.array([r["box"] for r in rows]);g=np.array([r["goal"] for r in rows])
    high=p>=model["threshold"]
    group=lambda mask:dict(n=int(mask.sum()),box_or_goal=int(y[mask].sum()),goals=int(g[mask].sum()))
    return dict(high=group(high),other=group(~high),loss=float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))))


def enriched(report):
    high,other=report["high"],report["other"]
    return high["box_or_goal"]>=5 and high["box_or_goal"]/max(1,high["n"])>=1.5*other["box_or_goal"]/max(1,other["n"])


if __name__=="__main__":
    parts=splits();OUT.mkdir(exist_ok=True,parents=True)
    frozen_json(OUT/"design.json",dict(method=
        "At eligible turnovers predict an opponent-controlled entry into our penalty area or a goal within 15 "
        "seconds, ending on regain or stoppage. Compare two-coordinate and player-geometry logistic models "
        "with fixed ridge 8. Choose by validation log loss with 1.5x danger in the upper training quartile "
        "versus all other positions and at least five positive flagged cases. Require the same enrichment on "
        "60 independent test games, then test the unchanged passing-lane context on the eligible high-risk "
        "subset of independent hosted replays. Treat the replay and full-match tests as causal validation."))
    sets={}
    for stage in ("train","validation","test"):
        with ProcessPoolExecutor(max_workers=3) as pool:
            sets[stage]=[r for rs in pool.map(scan,parts[stage]) for r in rs]
        if stage=="validation":
            models={k:fit(sets["train"],n) for k,n in (("position",2),("shape",len(sets["train"][0]["x"])))}
            scored={k:summary(sets["validation"],m) for k,m in models.items()}
            save(OUT/"validation.json",scored)
            accepted=[k for k,v in scored.items() if enriched(v)]
            if not accepted:
                print("No enriched validation model",scored,flush=True);break
            name=min(accepted,key=lambda k:scored[k]["loss"]);model=models[name]
            save(OUT/"model.json",model)
        if stage=="test":
            report=summary(sets[stage],model)
            save(OUT/"test.json",dict(model=name,passed=enriched(report),results=report))
            print(name,report,enriched(report),flush=True)
