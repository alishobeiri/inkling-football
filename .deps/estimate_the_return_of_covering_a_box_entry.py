"""Learn the five-second return of one covering step versus the incumbent input on identical entries."""
from collections import Counter
from pathlib import Path
import sys
from time import sleep

import numpy as np

from compare_clean_defenses import frozen_json
from defend_the_ball_carrier_at_the_box import geometry, options
from hard_evals import check, read, signature, verified_game
from match_store import save
from passing_targets import held_key
from replay_box_entry_choices import OUT as PAIRS, fixtures
from short_pass_projection import UNIT


OUT=PAIRS/"paired-cover-return"


def features(s,key,geom):
    # Measurements are relative to the carrier and our goal, usable on either touchline.
    heading=key if key in UNIT else held_key(s)
    alt=options(s,key)["cover"]
    u=UNIT.get(heading,(0.,0.))
    v=UNIT.get(alt,(0.,0.))
    return [min(30,geom[0]),min(18,geom[2]),max(-12,min(12,geom[3])),min(16,geom[4]),
            min(18,geom[5]),max(-15,min(15,geom[6])),min(16,geom[7]),geom[8],
            u[0]*v[0]+u[1]*v[1],int(key in ("r","R"))]


def counts(arm):
    return np.array([float(arm["conceded"]),float(arm["scored"]),float(arm["regain"] is not None),arm["box_ticks"]/10.])


def collect(group,paths,threat):
    from forecast_shot_or_pass_before_box_entry import predict
    from shot_preparation import facts
    rows=[]
    for path in paths:
        record=read(PAIRS/group/path.name)
        check(record["hashes"]["match"]==signature(path),"Different native box-entry match")
        g=verified_game(path.parent,record["seed"])
        for e in record["events"]:
            t=e["tick"]
            row=g["decisions"][t]
            s,k=row["state"],row["reply"]
            check(e["x"]==geometry(s,k) and e["buttons"]==options(s,k),"Reconstructed entry differs")
            x=features(s,k,e["x"])
            if threat:
                z=facts(g["decisions"],t)
                x.extend(predict(z,threat)[1:] if z is not None else [0.,0.])
            a,b=(counts(e["arms"][arm]) for arm in ("usual","cover"))
            rows.append(dict(seed=record["seed"],tick=t,x=x,different=k!=e["buttons"]["cover"],a=a,b=b))
    return rows


def fit(rows,penalty):
    relevant=[r for r in rows if r["different"]]
    values=np.array([r["x"] for r in relevant])
    y=np.array([r["b"]-r["a"] for r in relevant])
    mean=values.mean(axis=0)
    scale=values.std(axis=0).clip(.05)
    z=np.column_stack((np.ones(len(values)),((values-mean)/scale).clip(-4,4)))
    regular=np.eye(z.shape[1])*penalty*len(y)
    regular[0,0]=0
    weights=np.linalg.solve(z.T@z+regular,z.T@y)
    return dict(mean=mean.tolist(),scale=scale.tolist(),weights=weights.tolist(),penalty=penalty)


def advantage(x,model):
    z=((np.asarray(x)-model["mean"])/model["scale"]).clip(-4,4)
    return np.r_[1.,z]@model["weights"]


def select(x,model,margin):
    ga,gf,regain,time=advantage(x,model)
    return gf-ga+.08*regain-.01*time>margin


def grade(rows,model,margin):
    tally=Counter()
    for r in rows:
        picked=r["different"] and select(r["x"],model,margin)
        a=r["a"]
        b=r["b"] if picked else a
        tally.update(cases=1,changed=int(picked),prevented=int(a[0] and not b[0]),introduced=int(b[0] and not a[0]),
            usual_conceded=int(a[0]),conceded=int(b[0]),usual_scored=int(a[1]),scored=int(b[1]),
            usual_regains=int(a[2]),regains=int(b[2]))
    return dict(tally)


def passed(r):
    return (r["changed"]>=3 and r["conceded"]<r["usual_conceded"] and r["scored"]>=r["usual_scored"]
            and r["regains"]>=r["usual_regains"])


def main():
    with_threat=sys.argv[1:]==["with-threat"]
    check(with_threat or not sys.argv[1:],"Use geometry alone or with-threat")
    dest=OUT/("shot-and-pass" if with_threat else "geometry")
    dest.mkdir(parents=True,exist_ok=True)
    groups=fixtures()
    threat=None
    if with_threat:
        from forecast_shot_or_pass_before_box_entry import OUT as FORECAST
        for group in ("public","archived"):
            while not (FORECAST/(group+"-result.json")).is_file():
                sleep(4)
            if not read(FORECAST/(group+"-result.json"))["passed"]:
                print("Forecast did not qualify on",group,flush=True)
                return
        threat=read(FORECAST/"model.json")
    frozen_json(dest/"design.json",dict(code=signature(Path(__file__)),source=signature(PAIRS/"design.json"),
        threat=threat,method="Fit ridge regression on paired outcome differences from 80 training fixtures where "
        "shooting-lane cover and usual inputs differ. Predict differences in goals conceded, goals scored, secure regains "
        "and opposing box seconds. Fit coefficients on training only. Choose shrinkage and margin using 20 tuning "
        "fixtures. Freeze before comparing all 40 public and 60 separate fixtures. Require fewer concessions, "
        "preserved goals scored and regains, and three different actions on both groups before testing a hosted menu."))
    train=collect("train",groups["train"],threat)
    tune=collect("tune",groups["tune"],threat)
    trials=[]
    for penalty in (.25,1.,4.):
        model=fit(train,penalty)
        for margin in (0,.025,.05,.10):
            r=grade(tune,model,margin)
            if r["changed"]>=3:
                quality=(passed(r),r["usual_conceded"]-r["conceded"]+r["scored"]-r["usual_scored"],
                         r["regains"]-r["usual_regains"],margin,penalty)
                trials.append((quality,model,margin,r))
    if not trials:
        save(dest/"decision.json",dict(passed=False,reason="No tuning choice changed three entries"))
        return
    _,model,margin,tuning=max(trials,key=lambda v:v[0])
    frozen_json(dest/"model.json",dict(model=model,margin=margin))
    reports={"tune":tuning}
    for group in ("public","archived"):
        rows=collect(group,groups[group],threat)
        reports[group]=grade(rows,model,margin)
    decision=dict(passed=all(passed(reports[g]) for g in ("public","archived")),groups=reports)
    save(dest/"decision.json",decision)
    print(dest.name,decision,flush=True)


if __name__=="__main__":
    main()
