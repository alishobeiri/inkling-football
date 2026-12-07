"""Learn a movement ranking before contested Hard regains from matched native action forks."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from first_touch_value import predictors
from hard_evals import check, read, signature, verified_game
from learn_regain_approach_warning import OUT as WARNING, inputs
from match_store import save
from receiver_interception_risk import estimate
from short_pass_projection import UNIT


OUT = WARNING/"direction-values"
KEYS = tuple(UNIT)
MARGINS = (0., .5, 1., 2.)


def opportunities(game,model):
    selected=[]
    for t,row in enumerate(game["decisions"][:-80]):
        s=row["state"]
        if s["score"]!=[0,0]:
            break
        if (selected and t-selected[-1]<80) or s["ball"][0]>-.33 or row["reply"] not in UNIT:
            continue
        x=inputs(s)
        if x is not None and estimate(x,model)>=model["cut"]:
            selected.append(t)
            if len(selected)==3:
                break
    return selected


def fixture(args):
    from football_loop import state
    group,path = args
    dest=OUT/group/path.name
    if dest.is_file():
        return read(dest)
    g=verified_game(path.parent,int(path.stem[6:]))
    ticks=opportunities(g,read(WARNING/"model.json"))
    result=[]
    if ticks:
        rows=g["decisions"]
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0]
                for t,row in enumerate(rows[:ticks[-1]+1]):
                    if t in ticks:
                        s=row["state"]
                        check(state(raw,12,g["features"])==s,"Different starting position")
                        snap=env.get_state()
                        arms=[]
                        for key in KEYS:
                            trajectories=[]
                            for _ in range(2):
                                env.set_state(snap)
                                trajectory=[]
                                for j in range(t,t+10):
                                    action=keys[key] if j==t else rows[j]["action"]
                                    z=state(env.step(ids[action])[0][0],12,g["features"])
                                    if key==row["reply"]:
                                        check(z==rows[j+1]["state"],"Original continuation diverged")
                                    trajectory.append(z)
                                trajectories.append(trajectory)
                            check(trajectories[0]==trajectories[1],"Unstable native fork")
                            owners=[]
                            for z in trajectories[0]:
                                if z["score"]!=s["score"] or z["mode"]!="normal":
                                    break
                                owners.append(z["possession"][0])
                            arms.append(dict(key=key,x=predictors(s,key),own=owners.count(0),opponent=owners.count(1)))
                        env.set_state(snap)
                        result.append(dict(seed=g["seed"],tick=t,usual=row["reply"],arms=arms))
                    raw=env.step(ids[row["action"]])[0][0]
            finally:
                env.close()
    save(dest,result)
    return result


def arrays(rows):
    check(all(tuple(a["key"] for a in r["arms"])==KEYS for r in rows),"Changed heading order")
    return (np.array([[a["x"] for a in r["arms"]] for r in rows]),
            np.array([[a["own"] for a in r["arms"]] for r in rows]),
            np.array([[a["opponent"] for a in r["arms"]] for r in rows]))


def compare(rows,data,w,margin):
    x,us,them=data
    scores=x@w
    idx=np.arange(len(rows))
    usual=np.array([KEYS.index(r["usual"]) for r in rows])
    top=scores.argmax(axis=1)
    chosen=np.where(scores[idx,top]-scores[idx,usual]>margin,top,usual)
    change=chosen!=usual
    result={}
    for name,pick in (("usual",usual),("ranking",chosen)):
        result[name]=dict(our_ticks=int(us[idx,pick].sum()),opponent_ticks=int(them[idx,pick].sum()))
    net=us-them
    diff=net[idx,chosen]-net[idx,usual]
    by_seed=Counter()
    for r,d in zip(rows,diff):
        by_seed[r["seed"]]+=int(d)
    vals=np.array(list(by_seed.values()))
    sample=np.random.default_rng(4132).choice(vals,(4000,len(vals))).sum(axis=1)
    return dict(cases=len(rows),changed=int(change.sum()),groups=result,net_gain=int(diff.sum()),
                gain_per_game_95=(np.quantile(sample,[.025,.975])/len(vals)).tolist())


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(WARNING/"design.json")["fixtures"]
    frozen_json(OUT/"design.json",dict(fixtures=groups,evaluator=signature(Path(__file__)),
        estimator=signature(Path(predictors.__code__.co_filename)),forecast=signature(WARNING/"model.json"),
        method="From at most three disjoint scoreless alerts in the defensive third per game, test every native "
        "direction once and keep the next nine original inputs fixed. Verify each trajectory twice. Predict "
        "within-position differences in our controlled ticks minus opponent-controlled ticks over one second. "
        "Fit on 80 games, tune ridge penalty and minimum advantage on 20. On each of 40 public and 60 other "
        "games require at least five changes, positive net gain, no fewer own ticks and no more opposing ticks "
        "in aggregate. Evaluate any actual hosted context separately before promotion."))
    reports={}
    with ProcessPoolExecutor(3) as pool:
        for group in ("train","tune","public","archived"):
            (OUT/group).mkdir(exist_ok=True)
            rows=[r for block in pool.map(fixture,[(group,Path(f)) for f in groups[group]]) for r in block]
            data=arrays(rows)
            if group=="train":
                x,us,them=data
                a=(x-x.mean(axis=1,keepdims=True)).reshape(-1,x.shape[-1])
                scale=a.std(axis=0).clip(.05)
                a=a/scale
                y=us-them
                y=(y-y.mean(axis=1,keepdims=True)).ravel()
                fits={p:np.linalg.solve(a.T@a+p*np.eye(a.shape[1]),a.T@y)/scale for p in (10,50,250,1000)}
                continue
            if group=="tune":
                options=[]
                for penalty,w in fits.items():
                    for margin in MARGINS:
                        v=compare(rows,data,w,margin)
                        if v["changed"]>=5:
                            options.append((v["net_gain"],v["groups"]["ranking"]["our_ticks"],penalty,margin))
                _,_,penalty,margin=max(options)
                model=dict(weights=fits[penalty].tolist(),margin=margin,penalty=penalty)
                frozen_json(OUT/"model.json",model)
            r=compare(rows,data,np.array(model["weights"]),model["margin"])
            a,b=(r["groups"][k] for k in ("usual","ranking"))
            r["passed"]=r["net_gain"]>0 and r["changed"]>=5 and b["our_ticks"]>=a["our_ticks"] and b["opponent_ticks"]<=a["opponent_ticks"]
            reports[group]=r
            save(OUT/"results.json",reports)
            print(group,r,flush=True)
    save(OUT/"decision.json",dict(advance=all(reports[g]["passed"] for g in ("public","archived"))))


if __name__=="__main__":
    main()
