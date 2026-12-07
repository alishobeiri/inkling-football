"""Learn where the inside movement improves 30-second goal difference over Inkling's usual action."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import sys

import numpy as np

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from fit_crowded_regain_warning import fixtures
from learn_crowded_movement import OUT
from match_store import load_match, save
from receipt_field_value import features, scores
from test_receipt_outlet_matches import STUDY as FIELD

FIELDS=("carrier","goal_side_m","goal_line_m","centrality_m","gap","opponent_gap","rival_at_contact",
        "speed","sprint","original_to_ball","alternative_to_ball","turn","brief","early")


def design():
    frozen_json(OUT/"estimator-design.json",dict(features=list(FIELDS),
        targets=["actual net goals after 30s","equal mixture of actual net goals and net goals after 15s plus expected goals for minus against during the following 15s"],
        fitting="Standardized ridge regression on paired action advantages. Learn on the first 60 development fixtures. On the separate tuning fixtures choose the target, shrinkage (15 or 60), and a minimum predicted goal advantage (0, 0.05 or 0.1). At least 12 changed opportunities across six matches, positive observed net goals and no additional goals conceded required to select. Rank by paired goal difference then goals conceded then secure recoveries. Evaluate the frozen policy once on 40 other hard matches. Report the no-change action, unconditional turning and the conditional choice."))


def bootstrap(job):
    from football_loop import state
    path,source,dest=job
    if dest.exists():return json.loads(dest.read_text())
    records=json.loads(source.read_text())["records"]
    field=json.loads((FIELD/"field-value.json").read_text())
    assert field["report"]["usable"]
    game=load_match(path);rs=game["decisions"];fs=game["features"]
    result=[]
    if records:
        with simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                raw=env.reset()[0];j=0
                for record in records:
                    t=record["tick"]
                    while j<t:raw=env.step(ids[rs[j]["action"]])[0][0];j+=1
                    assert state_hash(state(raw,game["view"],fs))==record["state_hash"]
                    snap=env.get_state();short={}
                    for name,arm in record["arms"].items():
                        env.set_state(snap)
                        for key in arm["actions"][:150]:z=env.step(ids[keys[key]])[0][0]
                        mid=state(z,game["view"],fs)
                        if name=="usual":assert mid==rs[t+150]["state"]
                        # This fitted field model predicts the first goal during the next 15 seconds.
                        gf,ga=[v-u for v,u in zip(mid["score"],rs[t]["state"]["score"])]
                        plus,minus=scores(features(mid),field)
                        short[name]=gf-ga+plus-minus
                        for key in arm["actions"][150:]:z=env.step(ids[keys[key]])[0][0]
                        assert state_hash(state(z,game["view"],fs))==arm["end_hash"]
                    env.set_state(snap)
                    arms={k:{f:a[f] for f in ("gf","ga","secure","danger","outlet")} for k,a in record["arms"].items()}
                    result.append(dict(seed=game["seed"],tick=t,x=record["x"],arms=arms,bootstrap=short))
            finally:env.close()
    save(dest,result)
    return result


def data(group):
    listed=json.loads((OUT/"design.json").read_text())["groups"][group]
    archive={p.name:p for ps in fixtures().values() for p in ps}
    assert (OUT/(group+".json")).exists()
    folder=OUT/"targets"/group;folder.mkdir(exist_ok=True,parents=True)
    jobs=[(archive[n],OUT/group/n.replace("match-","seed-"),folder/n) for n in listed]
    with ProcessPoolExecutor(3) as pool:return [r for recs in pool.map(bootstrap,jobs) for r in recs]


def total(records,chosen):
    totals=Counter();changes=[];diff_by_match=Counter()
    for r,use in zip(records,chosen,strict=True):
        u=r["arms"]["usual"];a=r["arms"]["inside" if use else "usual"]
        totals.update({k:int(a[k]) for k in ("gf","ga","secure","danger","outlet")})
        diff_by_match[r["seed"]]+=a["gf"]-a["ga"]-u["gf"]+u["ga"]
        if use:changes.append(r["seed"])
    return dict(**totals,changes=len(changes),changed_games=len(set(changes)),
        gain=sum(diff_by_match.values()),better_games=sum(v>0 for v in diff_by_match.values()),
        worse_games=sum(v<0 for v in diff_by_match.values()))


def matrix(rs):return np.array([[r["x"][k] for k in FIELDS] for r in rs])


def fit(rs,mix,penalty):
    x=matrix(rs);mean=x.mean(0);scale=np.maximum(x.std(0),.03)
    x=np.clip((x-mean)/scale,-3,3)
    y=[]
    for r in rs:
        u=r["arms"]["usual"];a=r["arms"]["inside"]
        delta=a["gf"]-a["ga"]-u["gf"]+u["ga"]
        boot=r["bootstrap"]["inside"]-r["bootstrap"]["usual"]
        y.append((1-mix)*delta+mix*boot)
    bias=np.mean(y)
    w=np.linalg.solve(x.T@x+penalty*np.eye(len(FIELDS)),x.T@(np.array(y)-bias))
    return dict(mean=mean.tolist(),scale=scale.tolist(),weights=w.tolist(),bias=float(bias),
                fields=list(FIELDS),mix=mix,penalty=penalty)


def estimate(r,model):
    val=sum(w*max(-3,min(3,(r["x"][f]-m)/s)) for f,w,m,s in zip(model["fields"],model["weights"],model["mean"],model["scale"],strict=True))
    return val+model["bias"]


def report(rs,model):
    return dict(n=len(rs),usual=total(rs,[False]*len(rs)),every=total(rs,[True]*len(rs)),
                conditional=total(rs,[estimate(r,model)>model["cut"] for r in rs]) if model else None)


def main():
    design()
    train=data("train");tune=data("tune")
    candidates=[];training_checks=[]
    usual=total(tune,[False]*len(tune))
    for mix in (0.,.5):
        for penalty in (15,60):
            base=fit(train,mix,penalty)
            for cut in (0.,.05,.1):
                model=dict(base,cut=cut)
                score=report(tune,model)["conditional"]
                training_checks.append(dict(mix=mix,penalty=penalty,cut=cut,validation=score))
                if score["changes"]>=12 and score["changed_games"]>=6 and score["gain"]>0 and score["ga"]<=usual["ga"]:
                    candidates.append(((score["gain"],-score["ga"],score["secure"],-score["changes"]),model))
    frozen_json(OUT/"fit-evaluations.json",dict(baseline=usual,settings=training_checks))
    model=max(candidates,key=lambda pair:pair[0])[1] if candidates else None
    frozen_json(OUT/"estimator.json",dict(model=model,train=report(train,model),tune=report(tune,model)))
    if "--fit-only" in sys.argv:return
    if model:
        held=data("held")
    else:
        summary=json.loads((OUT/"held.json").read_text())
        held=[r for p in sorted((OUT/"held").glob("seed*.json")) for r in json.loads(p.read_text())["records"]]
        assert len(held)==summary["opportunities"]
    result=report(held,model)
    c=result["conditional"];usual=result["usual"]
    passed=bool(c and c["changes"]>=12 and c["changed_games"]>=6 and c["gain"]>0 and c["ga"]<=usual["ga"])
    save(OUT/"estimator-validation.json",dict(held=result,qualified=passed))
    print("30-second goal-value gate",passed,json.dumps(result),flush=True)


if __name__=="__main__":
    if "--design" in sys.argv:design()
    elif "--targets" in sys.argv:data(sys.argv[sys.argv.index("--targets")+1])
    else:main()
