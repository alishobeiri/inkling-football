"""Check whether location and defensive cover predict the cost of a possession loss on held-out games."""
import json
from math import log

import numpy as np
from audit_own_half_losses import OUT
from calibrate_defensive_pass_power import OUT as PROJECT
from match_store import save

GROUPS=("non-shot in opposing half","non-shot in own half with support","non-shot in own half with limited cover")


def group_counts(games):
    return {label:[sum(g["counts"].get(label,{}).get(k,0) for g in games) for k in ("losses","goals")] for label in GROUPS}


def fit(games):
    c=group_counts(games)
    n=sum(row[0] for row in c.values())
    y=sum(row[1] for row in c.values())
    prior=(y+.5)/(n+1)
    return prior,{label:(goals+40*prior)/(losses+40) for label,(losses,goals) in c.items()}


if __name__=="__main__":
    report=json.loads((OUT/"current-player-turnovers.json").read_text())
    games=report["matches"]
    n=len(games)
    assert len({g["seed"] for g in games})==n==204
    counts=group_counts(games)
    measured=json.loads((PROJECT/"possession-and-results.json").read_text())
    assert sum(g[0] for g in counts.values())==measured["baseline_counts"]["giveaways"]
    splits=np.array_split(np.random.default_rng(84519).permutation(n),5)
    errors=[]
    predictions=[]
    for fold in splits:
        held=set(fold.tolist())
        flat,probs=fit([g for i,g in enumerate(games) if i not in held])
        for i in sorted(held):
            actual=group_counts([games[i]])
            values={}
            for name,p in (("flat",{k:flat for k in GROUPS}),("by_position",probs)):
                logloss=brier=expected=0
                for label,(total,goals) in actual.items():
                    rate=p[label]
                    logloss-=goals*log(rate)+(total-goals)*log(1-rate)
                    brier+=goals*(1-rate)**2+(total-goals)*rate**2
                    expected+=total*rate
                values[name]=dict(logloss=logloss,brier=brier,expected=expected)
            errors.append((values["by_position"]["logloss"]-values["flat"]["logloss"],sum(v[0] for v in actual.values())))
            predictions.append(dict(seed=games[i]["seed"],counts=actual,predicted=values))
    e=np.asarray(errors)
    ix=np.random.default_rng(815).integers(0,n,(3000,n))
    interval=np.quantile(e[ix,0].sum(1)/e[ix,1].sum(1),[.025,.975]).tolist()
    total=sum(row[0] for row in counts.values())
    metrics={key:{m:sum(r["predicted"][key][m] for r in predictions)/total for m in ("logloss","brier")}
             for key in ("flat","by_position")}
    baseline,model=fit(games)
    passed=metrics["by_position"]["logloss"]<metrics["flat"]["logloss"] and metrics["by_position"]["brier"]<metrics["flat"]["brier"]
    save(PROJECT/"turnover-cost-validation.json",dict(groups=counts,coverage=total,tests=metrics,passed=passed,
         logloss_change_match_bootstrap_95pct=interval,ordinary_risk=baseline,estimated_risk=model,
         method="Five folds split by full match. For each non-shot giveaway, predict a goal before the "
         "opposition's next possession ends. Compare equal penalty on every loss with three predeclared "
         "categories. In our half, limited cover means at most one active outfielder other than the carrier "
         "closer to our goal at our last controlled touch. Shrink each group's training rate toward the pooled "
         "rate by 40 equivalent losses. Evaluate probabilities on other matches. This is an outcome estimate "
         "conditional on losing the ball and is separate from the chance that a particular action loses it.",
         predictions=predictions))
    print(counts,metrics,interval,model,passed)
