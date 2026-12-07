"""Learn first-touch alternatives from hard-game rollouts and check them on separate matches."""
from collections import Counter
import json
import time

import numpy as np

from compare_clean_defenses import frozen_json
from hard_first_touch import best
from match_store import save
from probe_hard_first_touch import DEST

PHASES=("approach","receipt")
PENALTIES=(40,160)
CUTS=(.015,.055,.12)


def reward(a):
    return a["gf"]-a["ga"]+.08*a["teammate"]+.06*a["secure"]-.12*a["lost"]


def fit(rs,penalty):
    models={}
    for name in ("space","stride","close","ease","pass","clear"):
        pool=[r for r in rs if name in r["options"] and r["options"][name]!=r["options"]["usual"]]
        if len(pool)<35:continue
        x=np.array([r["x"] for r in pool]);y=np.array([reward(r["arms"][r["options"][name]])-
                         reward(r["arms"][r["options"]["usual"]]) for r in pool])
        mu=x.mean(0);scale=np.maximum(.12,x.std(0));z=np.clip((x-mu)/scale,-3,3)
        center=z.mean(0);a=z-center;b=y.mean();w=np.linalg.solve(a.T@a+penalty*np.eye(a.shape[1]),a.T@(y-b))
        models[name]=dict(bias=float(b-center@w),weights=w.tolist(),mean=mu.tolist(),scale=scale.tolist(),n=len(pool))
    return models


def outcomes(rs,models,cut):
    counts=Counter();delta=Counter();usage=Counter()
    for r in rs:
        f=dict(phase=r["phase"],x=r["x"],opts=r["options"])
        selected=best(f,dict(models=models,threshold=cut))
        base=r["arms"][r["options"]["usual"]];pick=r["arms"][r["options"][selected or "usual"]]
        counts["n"]+=1
        if selected:counts["changes"]+=1;usage[selected]+=1
        for k in ("gf","ga","secure","lost","teammate"):
            counts["original_"+k]+=base[k]
            delta[k]+=int(pick[k])-int(base[k])
        delta["reward"]+=reward(pick)-reward(base)
    return dict(counts=counts,delta=delta,usage=usage)


def main():
    frozen_json(DEST/"fit-design.json",dict(reward="10-second goal difference + 0.08 for a teammate before any loss "
        "+ 0.06 for six secure frames - 0.12 for opponent possession within two seconds of uninterrupted play.",
        selection="Fit per-action ridge estimates of incremental reward. Three whole-game cross-validation folds in "
        "the earlier sixty fixtures choose ridge and cutoff. Maximize paired return among configurations with "
        "at least 15 changed windows. Freeze chosen phases and coefficients before evaluating the recent forty. "
        "Also compare actual closed-loop games because archived continuations cannot react to changed possession."))
    design=json.loads((DEST/"design.json").read_text())
    for _ in range(600):
        if all((DEST/g/path.split('/')[-1]).exists() for g,ps in design["groups"].items() for path in ps):break
        time.sleep(2)
    else:raise RuntimeError("Missing paired rollout records")
    records={g:[r for p in sorted((DEST/g).glob("match-*.json")) for r in json.loads(p.read_text())] for g in design["groups"]}
    train=records["earlier"];results=[]
    for penalty in PENALTIES:
        for phase in PHASES:
            group=[r for r in train if r["phase"]==phase];folds=[]
            for n in range(3):
                model=fit([r for r in group if r["seed"]%3!=n],penalty)
                folds.append(([r for r in group if r["seed"]%3==n],{phase:model}))
            for cut in CUTS:
                stats=[outcomes(rs,models,cut) for rs,models in folds]
                changes=sum(s["counts"]["changes"] for s in stats)
                results.append(dict(phase=phase,penalty=penalty,cut=cut,changes=changes,
                    gain=sum(s["delta"]["reward"] for s in stats),ga=sum(s["delta"]["ga"] for s in stats)))
    # Use a common cutoff in the live model. Choose phase membership and ridge by cross-fitted scores.
    candidates=[]
    for cut in CUTS:
        rows=[r for r in results if r["cut"]==cut and r["changes"]>=15]
        bests=[max((r for r in rows if r["phase"]==p),key=lambda r:r["gain"],default=None) for p in PHASES]
        use=[r for r in bests if r and r["gain"]>0]
        if use:candidates.append((sum(r["gain"] for r in use),cut,use))
    if candidates:
        _,cut,use=max(candidates,key=lambda c:c[0])
    else:
        winner=max((r for r in results if r["changes"]>=15),key=lambda r:r["gain"])
        cut=winner["cut"];use=[winner]
    cfg=dict(threshold=cut,phases=[r["phase"] for r in use],models={r["phase"]:fit(
             [x for x in train if x["phase"]==r["phase"]],r["penalty"]) for r in use})
    frozen_json(DEST/"policy.json",cfg)
    report={g:{p:outcomes([r for r in rs if r["phase"]==p],cfg["models"],cut) for p in PHASES} for g,rs in records.items()}
    save(DEST/"fit.json",dict(crossfit=results,selected=use,results=report))
    print("Selected from earlier games",use,"independent",report["recent"],flush=True)


if __name__=="__main__":main()
