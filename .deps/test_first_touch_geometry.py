"""Test a shared value estimate for buttons, with velocity and passing geometry, on held-out games."""
import json
from collections import Counter

import numpy as np

from audit_first_hard_concessions import folders
from compare_clean_defenses import frozen_json
from first_touch_value import predictors
from fit_hard_first_touch import reward
from hard_first_touch import situation
from match_store import load_match,save
from probe_hard_first_touch import DEST
from short_pass_projection import UNIT

OUT=DEST/"shared-geometry"


def action_vector(s,f,k):
    x=f["x"]
    physical=[1, x[0]/54.4, x[1]/33, min(3.5,x[2])/3.5, min(10,x[3])/10,
              min(4,x[4])/4, x[5], min(3,x[6])/3, min(4,x[9])/4, *x[10:12],
              min(8,x[14])/8,min(10,x[15])/10,x[16]]
    category=k if k in "plhsRdrw5" else "move" if k in UNIT else "other"
    classes=("move","p","l","h","s","R","d","r","w","5","other")
    heading=k if k in UNIT else f["head"]
    # Reuse the observed-ball trajectory and the estimated distance between the
    # player, challenger and ball after one, three and six ticks of movement.
    geom=predictors(s,heading)[:22] if heading in UNIT else [0.]*22
    return [v*int(category==c) for c in classes for v in physical]+geom+[x[16]*v for v in geom]


def extract(group):
    rows=[]
    for folder in folders()[group]:
        for path in sorted(folder.glob("match-*.json")):
            records=json.loads((DEST/group/path.name).read_text())
            game=load_match(path)
            for r in records:
                i=r["tick"];usual=r["options"]["usual"]
                f=situation(game["decisions"],i,usual)
                assert f["opts"]==r["options"]
                keys=list(r["arms"])
                a=np.array([action_vector(game["decisions"][i]["state"],f,k) for k in keys])
                reference=keys.index(usual)
                y=np.array([reward(r["arms"][k]) for k in keys])
                rows.append(dict(r=r,keys=keys,ref=reference,x=a-a[reference],y=y-y[reference]))
    return rows


def fit(rows,penalty):
    # Each starting state carries the same total weight, regardless of menu size.
    a=np.concatenate([np.delete(r["x"],r["ref"],axis=0) for r in rows])
    b=np.concatenate([np.delete(r["y"],r["ref"]) for r in rows])
    w=np.concatenate([np.full(len(r["keys"])-1,1/(len(r["keys"])-1)) for r in rows])
    scale=np.maximum(.15,np.sqrt(np.average(a*a,axis=0,weights=w)))
    z=np.clip(a/scale,-4,4)
    coef=np.linalg.solve(z.T@(w[:,None]*z)+penalty*np.eye(z.shape[1]),z.T@(w*b))
    return scale,coef


def evaluate(rows,model):
    scale,coef=model;out=[]
    for x in rows:
        score=np.clip(x["x"]/scale,-4,4)@coef
        idx=int(score.argmax());key=x["keys"][idx];r=x["r"]
        usual=r["arms"][r["options"]["usual"]];alt=r["arms"][key]
        out.append((float(score[idx]),dict(changes=1,reward=reward(alt)-reward(usual),
             gf=alt["gf"]-usual["gf"],ga=alt["ga"]-usual["ga"],lost=int(alt["lost"])-int(usual["lost"]))))
    return out


def summarize(predictions,threshold):
    counts=Counter()
    for estimate,deltas in predictions:
        if estimate>threshold:counts.update(deltas)
    return counts


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(selection="Use the same earlier sixty matches as the separate-per-action ridge. "
        "Fit a shared ridge to alternative-minus-usual action features, including physical ball arrival, overlap with the "
        "challenger and the passing angle. Use three whole-match folds and require at least 20 changes, positive return "
        "and no additional goals allowed. Choose regularization and threshold on training folds only. Test the resulting "
        "single candidate on the forty archived check games. Advance only for positive return, no more concessions, "
        "and at least ten changed check windows. All continuations after the intervention use archived buttons."))
    earlier=extract("earlier")
    choices=[]
    for penalty in (40,160,640):
        predictions=[]
        for fold in range(3):
            model=fit([p for p in earlier if p["r"]["seed"]%3!=fold],penalty)
            predictions.extend(evaluate([p for p in earlier if p["r"]["seed"]%3==fold],model))
        for threshold in (.015,.04,.08):
            c=summarize(predictions,threshold)
            choices.append(dict(penalty=penalty,threshold=threshold,stats=dict(c)))
    feasible=[p for p in choices if p["stats"].get("changes",0)>=20 and
              p["stats"]["reward"]>0 and p["stats"]["ga"]<=0]
    result=dict(training=len(earlier),crossfit=choices,eligible=bool(feasible),passed=False)
    if feasible:
        pick=max(feasible,key=lambda p:p["stats"]["reward"])
        scale,coef=fit(earlier,pick["penalty"])
        recent=extract("recent")
        stats=summarize(evaluate(recent,(scale,coef)),pick["threshold"])
        result.update(selected=pick,check_size=len(recent),check=stats,
                      passed=stats["reward"]>0 and stats["ga"]<=0 and stats["changes"]>=10)
        if result["passed"]:
            save(OUT/"model.json",dict(scale=scale.tolist(),coef=coef.tolist(),threshold=pick["threshold"]))
    save(OUT/"results.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
