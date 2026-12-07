"""Fit a pre-contact estimate of first-goal risk from an actual opposing shot."""
from math import atan2, log1p
from pathlib import Path

import numpy as np

from compare_clean_defenses import frozen_json
from hard_evals import check,read,signature
from locate_first_goals_against_the_sprint_player import OUT as SHOTS
from match_store import save
from trace_the_sprint_players_matches import OUT as TRACES


OUT=SHOTS/"shot-quality"
MODELS=("constant","location","location and cover")
RIDGE=.035


def variables(view, model):
    if model=="constant":
        return []
    half=3.66
    width,depth=view["width"],max(.01,view["depth"])
    aperture=atan2(2*half*depth,depth*depth+width*width-half*half)
    x=[log1p(view["distance"]),aperture]
    if model=="location and cover":
        x.extend([log1p(view["nearest_gap"]),int(view["any_screen"]),view["keeper_depth"],
                  view["keeper_gap"]-view["distance"]])
    return x


def examples(group,paths):
    data=[]
    for path in paths:
        packet=read(SHOTS/group/Path(path).name)
        for shot in packet["shots"]:
            view=next((v for v in shot["reads"] if v["offset"]==0),None)
            if view:
                data.append(dict(seed=packet["seed"],tick=shot["tick"],view=view,y=int(shot["scoring"])))
    return data


def fit(rows,model):
    x=np.asarray([variables(r["view"],model) for r in rows],dtype=float)
    y=np.asarray([r["y"] for r in rows])
    check(0<y.sum()<len(y),"Need both scoring and unsuccessful shots")
    mean=x.mean(axis=0)
    scale=x.std(axis=0).clip(.05)
    z=np.column_stack((np.ones(len(y)),(x-mean)/scale))
    penalty=np.eye(z.shape[1])*RIDGE*len(y)
    penalty[0,0]=0
    w=np.zeros(z.shape[1])
    for _ in range(40):
        p=1/(1+np.exp(-np.clip(z@w,-25,25)))
        step=np.linalg.solve(z.T@((p*(1-p))[:,None]*z)+penalty,z.T@(p-y)+penalty@w)
        w-=step
        if np.max(np.abs(step))<1e-7:
            break
    return dict(model=model,mean=mean.tolist(),scale=scale.tolist(),weights=w.tolist())


def probability(view,cfg):
    x=np.asarray(variables(view,cfg["model"]))
    z=np.clip((x-cfg["mean"])/cfg["scale"],-5,5)
    w=cfg["weights"]
    return float(1/(1+np.exp(-np.clip(w[0]+z@np.asarray(w[1:]),-25,25))))


def metrics(rows,preds):
    y=np.asarray([e["y"] for e in rows])
    p=np.asarray(preds)
    c={}
    for lo,hi in ((0,.10),(.10,.20),(.20,.35),(.35,1.01)):
        i=(p>=lo)&(p<hi)
        c[str(lo)]=dict(shots=int(i.sum()),goals=int(y[i].sum()),expected=float(p[i].sum()))
    return dict(shots=len(y),goals=int(y.sum()),expected=float(p.sum()),brier=float(np.mean((p-y)**2)),
        log_loss=float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))),bands=c)


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(TRACES/"design.json")["fixtures"]
    check({Path(p).name for p in groups["public"]}.isdisjoint(Path(p).name for p in groups["archived"]),
          "Shared shot training and validation fixtures")
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),source=signature(SHOTS/"design.json"),
        ridge=RIDGE,method="Each native opposing open-play shot before the first concession with an observation "
        "at contact. Its binary outcome is whether it was the physical scoring shot. Use only contact-time "
        "geometry. Compare a constant, distance plus visible goal angle, and that geometry plus defender "
        "and goalkeeper cover. Select by Brier score on predictions that hold out every shot in the current "
        "public fixture. Freeze the model before scoring 60 separate archived games. For use as a defensive "
        "evaluation require lower Brier and log loss than the frozen constant in both cohorts."))
    train=examples("public",groups["public"])
    public={}
    for name in MODELS:
        models={seed:fit([e for e in train if e["seed"]!=seed],name) for seed in {e["seed"] for e in train}}
        public[name]=metrics(train,[probability(e["view"],models[e["seed"]]) for e in train])
    best=min(MODELS,key=lambda k:public[k]["brier"])
    model=fit(train,best)
    frozen_json(OUT/"model.json",model)
    test=examples("archived",groups["archived"])
    held={}
    for name in MODELS:
        cfg=fit(train,name)
        held[name]=metrics(test,[probability(e["view"],cfg) for e in test])
    passed=all(r[best][k]<r["constant"][k] for r in (public,held) for k in ("brier","log_loss"))
    result=dict(selected=best,passed=passed,public=public,archived=held)
    save(OUT/"results.json",result)
    print(best,passed,[(g,r[best]["shots"],r[best]["goals"],r[best]["expected"],r["constant"]["brier"],r[best]["brier"])
                       for g,r in (("public",public),("archived",held))],flush=True)


if __name__=="__main__":
    main()
