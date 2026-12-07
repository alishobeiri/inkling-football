"""Learn concession risk on older hard matches, then test which touch helps at high risk."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from audit_first_hard_concessions import folders
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT
from first_touch_danger import features,log_odds
from fit_hard_first_touch import reward
from hard_first_touch import situation
from match_store import load_match,save
from probe_hard_first_touch import DEST

OUT=DEST/"danger"


def sources():
    found={}
    for p in sorted((ROOT/"runs/hard-development").rglob("summary.json")):
        if p.parent.name!="usual" or not (p.parent/"settings.json").is_file():
            continue
        settings=json.loads((p.parent/"settings.json").read_text())
        if settings["scenario"]!="11_vs_11_hard_stochastic":continue
        for game in sorted(p.parent.glob("match-*.json")):
            seed=int(game.stem[6:])
            if 16745<=seed<18625:found.setdefault(seed,game)
    return list(found.values())


def observations(path):
    game=load_match(path);rows=game["decisions"];out=[];previous={}
    for i,r in enumerate(rows[:-100]):
        if r["state"]["score"][1]:break
        if r.get("target_comparison"):continue
        f=situation(rows,i,r["reply"])
        if not f or i-previous.get(f["phase"],-20)<12:continue
        previous[f["phase"]]=i
        out.append((features(r["state"],f),int(rows[i+100]["state"]["score"][1]>0)))
    return out


def fit(rows):
    X=np.array([r[0] for r in rows]);y=np.array([r[1] for r in rows])
    mu=X.mean(0);scale=np.maximum(.15,X.std(0))
    z=np.column_stack([np.ones(len(y)),np.clip((X-mu)/scale,-3,3)])
    coef=np.zeros(z.shape[1]);coef[0]=np.log(y.mean()/(1-y.mean()))
    reg=np.eye(len(coef))*25;reg[0,0]=0
    for _ in range(15):
        p=1/(1+np.exp(-z@coef))
        step=np.linalg.solve(z.T@((p*(1-p))[:,None]*z)+reg,z.T@(p-y)+reg@coef)
        coef-=step
        if np.max(np.abs(step))<1e-6:break
    return dict(mean=mu.tolist(),scale=scale.tolist(),bias=float(coef[0]),weights=coef[1:].tolist())


def linked(group,model):
    out=[]
    for d in folders()[group]:
        for p in sorted(d.glob("match-*.json")):
            rs=json.loads((DEST/group/p.name).read_text());g=load_match(p)
            for r in rs:
                i=r["tick"];f=situation(g["decisions"],i,r["options"]["usual"])
                assert f["opts"]==r["options"]
                risk=log_odds(features(g["decisions"][i]["state"],f),model)
                out.append((risk,r))
    return out


def assess(records,p):
    c=Counter()
    for risk,r in records:
        if r["phase"]!=p["phase"]:continue
        usual=r["arms"][r["options"]["usual"]]
        c.update(total=1,all_ga=usual["ga"])
        if risk<p["cut"]:continue
        c.update(at_risk=1,risk_ga=usual["ga"])
        k=r["options"].get(p["kind"])
        if not k or k==r["options"]["usual"]:continue
        alt=r["arms"][k]
        c.update(changes=1,gf=alt["gf"]-usual["gf"],ga=alt["ga"]-usual["ga"],
                 lost=int(alt["lost"])-int(usual["lost"]),gain=reward(alt)-reward(usual))
    return c


def main():
    OUT.mkdir(exist_ok=True)
    paths=sources()
    frozen_json(OUT/"design.json",dict(hazard_training=list(map(str,paths)),
        method="Fit fixed-penalty logistic regression for an opponent goal within ten seconds, on distinct older hard games. "
        "Include supporting players between the ball and goal, keeper depth, both runners' velocities and ball flight. "
        "On the sixty more recent training fixtures, choose one phase, one risk cutoff and one legal intervention using native "
        "paired action returns. Require at least fifteen alternatives, fewer goals conceded and positive return. Confirm on the "
        "forty later replay fixtures with at least eight alternatives, fewer goals conceded and positive goal difference gain."))
    with ProcessPoolExecutor(max_workers=3) as pool:
        rs=[r for rows in pool.map(observations,paths) for r in rows]
    model=fit(rs)
    earlier=linked("earlier",model)
    choices=[]
    for phase in ("approach","receipt"):
        risks=[a for a,r in earlier if r["phase"]==phase]
        for quantile in (.70,.85,.92):
            cut=float(np.quantile(risks,quantile))
            for kind in ("space","stride","ease","close","pass","clear"):
                p=dict(phase=phase,quantile=quantile,cut=cut,kind=kind)
                choices.append(dict(**p,stats=assess(earlier,p)))
    feasible=[p for p in choices if p["stats"]["changes"]>=15 and p["stats"]["ga"]<0 and p["stats"]["gain"]>0]
    report=dict(training_games=len(paths),training_windows=len(rs),goals_in_window=sum(r[1] for r in rs),
                choices=choices,passed=False)
    if feasible:
        winner=max(feasible,key=lambda p:(p["stats"]["gain"],-p["stats"]["ga"]))
        recent=linked("recent",model);c=assess(recent,winner)
        report.update(selected=winner,check=c,passed=c["changes"]>=8 and c["ga"]<0 and c["gf"]-c["ga"]>0)
        save(OUT/"candidate.json",dict(model=model,**{k:v for k,v in winner.items() if k!="stats"}))
    save(OUT/"results.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="choices"}),flush=True)


if __name__=="__main__":main()
