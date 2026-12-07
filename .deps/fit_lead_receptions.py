"""Fit paired action values by football match and test the frozen ranking on separate seeds."""
import json
import sys
import numpy as np

from compare_clean_defenses import frozen_json
from match_store import save
from probe_lead_receptions import OUT,files
from short_pass_projection import UNIT

KEYS=list(UNIT)
PHASES=("both","1","-1")
STRENGTHS=(8.,40.)
CUTS=(.025,.07,.12)


def value(a):
    return a["gf"]-1.25*a["ga"]+.18*a["secure"]+.12*(a["own"]-a["opp"])/30-.12*a["box"]/80


def load(group):
    rows=[]
    for p in files()[group]:
        g=json.loads((OUT/group/p.name).read_text())
        for r in g["records"]:
            x=np.array([r["features"][k] for k in KEYS]);y=np.array([value(r["arms"][k]) for k in KEYS])
            # Demeaning targets per identical snapshot removes between-position value differences.
            rows.append(dict(r,x=x-x.mean(axis=0),y=y-y.mean()))
    return rows


def weights(rows,penalty):
    x=np.concatenate([r["x"] for r in rows]);y=np.concatenate([r["y"] for r in rows])
    scale=np.maximum(.15,x.std(axis=0))
    z=x/scale
    return (np.linalg.solve(z.T@z+penalty*np.eye(z.shape[1]),z.T@y)/scale).tolist()


def choose(row,policy):
    current=row["usual"]
    if policy["phase"] not in ("both",str(row["phase"])) or policy["method"]=="usual":
        return current
    if policy["method"]!="fitted":
        return row["geometry"][policy["method"]]
    values=row["x"]@policy["weights"]
    best=int(values.argmax())
    return KEYS[best] if values[best]-values[KEYS.index(current)]>=policy["threshold"] else current


def totals(pairs):
    s=dict(windows=len(pairs),changed=0,gf=0,ga=0,secure=0,controlled=0,own=0,opp=0,box=0,lost=0,return_sum=0.)
    for r,k in pairs:
        a=r["arms"][k]
        s["changed"]+=k!=r["usual"];s["controlled"]+=a["regained"]
        for f in ("gf","ga","secure","own","opp","box","lost"):s[f]+=a[f]
        s["return_sum"]+=value(a)
    s["return_sum"]=round(s["return_sum"],4)
    return s


def base(rows):return totals([(r,r["usual"]) for r in rows])


def candidates():
    for phase in PHASES:
        for method in ("meet","shield"):
            yield dict(method=method,phase=phase)
        for strength in STRENGTHS:
            for cut in CUTS:
                yield dict(method="fitted",phase=phase,penalty=strength,threshold=cut)


def main():
    frozen_json(OUT/"fit-design.json",dict(phases=list(PHASES),strengths=list(STRENGTHS),cutoffs=list(CUTS),
        reward="Eight-second goals for - 1.25*goals against + .18 for five consecutive possession ticks + .12 times "
        "net possession fraction in the first three seconds - .12 times the fraction of eight seconds in deep central opponent possession.",
        selection="Compare movement towards the predicted contact point, through the challenger's far shoulder, and a regularized "
        "ranking of all eight directions. Use five out-of-match folds on development. Require a positive return, minimum "
        "twelve altered windows, no extra goals against and no fewer secured balls on development folds. Freeze the best "
        "before opening validation. Qualify when the holdout improves return without extra goals against and either secure "
        "recoveries or goal margin strictly improves. Test full games with hosted choices."))
    dev=load("development");usual=base(dev);folds=[]
    for fold in range(5):
        train=[r for r in dev if r["seed"]%5!=fold]
        folds.append(([r for r in dev if r["seed"]%5==fold],{v:weights(train,v) for v in STRENGTHS}))
    cv=[]
    for policy in candidates():
        pairs=[]
        for rows,w in folds:
            cfg=dict(policy,weights=w.get(policy.get("penalty")))
            pairs.extend((r,choose(r,cfg)) for r in rows)
        cv.append((policy,totals(pairs)))
    possible=[(p,s) for p,s in cv if s["return_sum"]>usual["return_sum"] and s["changed"]>=12
              and s["ga"]<=usual["ga"] and s["secure"]>=usual["secure"]]
    if not possible:
        save(OUT/"fit.json",dict(development=usual,crossfit=cv,qualified=False))
        print("No qualifying development policy",usual,max((s["return_sum"],p["method"]) for p,s in cv))
        return
    rule,score=max(possible,key=lambda x:(x[1]["return_sum"],-x[1]["ga"],x[1]["secure"]))
    policy=dict(rule)
    if rule["method"]=="fitted":policy["weights"]=weights(dev,rule["penalty"])
    frozen_json(OUT/"policy.json",policy)
    if "--development" in sys.argv:
        print(json.dumps(dict(rule=rule,usual=usual,selected=score)))
        return
    held=load("validation");a=base(held);b=totals([(r,choose(r,policy)) for r in held])
    eligible=b["return_sum"]>a["return_sum"] and b["ga"]<=a["ga"] and (b["secure"]>a["secure"] or b["gf"]-b["ga"]>a["gf"]-a["ga"])
    result=dict(development=dict(usual=usual,crossfit_selected=score),choice=rule,crossfit=cv,validation=dict(usual=a,selected=b),
                qualified=eligible)
    save(OUT/"fit.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="crossfit"}))


if __name__=="__main__":main()
