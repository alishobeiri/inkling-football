"""Predict a Hard reference defender's next position from the visible pitch, independent of its next button."""
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
from random import Random

import numpy as np

from benchmark_reference_hard import OUT as REF
from compare_clean_defenses import frozen_json
from delivery_approach import displacement
from hard_evals import TRIALS,check,read,signature
from match_store import save
from passing_targets import held_key
from replay_box_entry_choices import PARENT
from short_pass_projection import UNIT
from shot_preparation import M,metres


OUT=TRIALS/"where-a-strong-defender-runs-v2"
STEPS=6


def geometry(s):
    n=s["active"]
    side,carrier=s["possession"]
    if not n or side!=1 or not carrier or s["mode"]!="normal":
        return
    ball=metres(s["ball"])
    if ball[0]>0:
        return
    me=metres(s["ours"][n])
    attack=metres(s["theirs"][carrier])
    if dist(me,attack)>23:
        return
    sign=1 if ball[1]>=0 else -1
    def observed(p):
        return [p[0],p[1]*sign]
    def relative(p):
        return observed((p[0]-me[0],p[1]-me[1]))
    motion=metres(s["ours_direction"][n])
    key=held_key(s)
    facts=[M+me[0],me[1]*sign,*relative(attack),*relative(ball),s["ball"][2],
           *observed(motion),*observed(metres(s["theirs_direction"][carrier])),
           *observed(metres(s["ball_direction"])),*observed(UNIT.get(key,(0.,0.))),
           float(s["active"]<=4),float("sprint" in s["sticky"])]
    for team,exclude in (("ours",{0,n}),("theirs",{0,carrier})):
        other=sorted((dist(metres(p),attack),j) for j,(p,on) in enumerate(zip(s[team],s[team+"_active"]))
                     if on and j not in exclude)[:2]
        for _,j in other:
            facts.extend(relative(metres(s[team][j])))
            facts.extend(observed(metres(s[team+"_direction"][j])))
    facts.extend(relative(metres(s["ours"][0])))
    return facts,sign


def replay(seed):
    from evaluate_inkling import DIFFICULTIES,simulator_slot
    from football_loop import football,state
    source=REF/f"seed-{seed}.json"
    dest=OUT/"replays"/f"{seed}.npz"
    record=read(source)
    if dest.exists():
        with np.load(dest) as samples:
            check(samples["source"].item()==signature(source),"Teacher tape changed")
        return
    motion=read(PARENT/"players/current/features.json")["defend_wide_delivery"]["approach_model"]
    with simulator_slot():
        env=football.create_environment(env_name=DIFFICULTIES["hard"],representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set="default",render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            public_view={"demonstration_scout":True}
            states=[state(raw,12,public_view)]
            for t,action in enumerate(record["actions"]):
                obs,_,done,_=env.step(action)
                check(done==(t==3000),"Wrong final whistle in reference replay")
                states.append(state(obs[0],12,public_view))
            check(states[-1]["score"]==record["score"] and len(states)==3002,"Different reference result")
        finally:
            env.close()
    data={name:[] for name in ("x","target","velocity","hold","stable","tick")}
    for t in range(0,len(states)-STEPS,2):
        s=states[t]
        features=geometry(s)
        if not features:
            continue
        vector,sign=features
        n=s["active"]
        future=states[t+STEPS]
        if future["score"]!=s["score"] or any(z["mode"]!="normal" for z in states[t+1:t+STEPS+1]):
            continue
        here=metres(s["ours"][n])
        there=metres(future["ours"][n])
        vx,vy=metres(s["ours_direction"][n])
        dx,dy=displacement(s,"5",STEPS,motion) or (STEPS*vx,STEPS*vy)
        for k,v in dict(x=vector,target=[there[0]-here[0],(there[1]-here[1])*sign],
                        velocity=[STEPS*vx,STEPS*vy*sign],hold=[dx,dy*sign],
                        stable=all(z["active"]==n for z in states[t+1:t+STEPS+1]),tick=t).items():
            data[k].append(v)
    tmp=dest.with_suffix(".writing.npz")
    np.savez_compressed(tmp,source=signature(source),**{k:np.asarray(v) for k,v in data.items()})
    tmp.replace(dest)


def hidden(x,model):
    scaled=np.clip((x-model["mean"])/model["scale"],-5,5)
    return np.column_stack((np.ones(len(x)),scaled,np.tanh(scaled@model["projection"]+model["offset"])))


def forecast(x,velocity,model):
    return velocity+hidden(np.atleast_2d(x),model)@model["weights"]


def fit(seeds):
    records={}
    for g,ids in seeds.items():
        rows=[]
        for seed in ids:
            with np.load(OUT/"replays"/f"{seed}.npz") as d:
                rows.append({**{k:d[k] for k in ("x","target","velocity","hold","stable")}, "seed":np.repeat(seed,len(d["x"]))})
        records[g]={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    a=records["train"]; x=a["x"]
    rng=np.random.default_rng(312)
    model=dict(mean=x.mean(0),scale=np.maximum(x.std(0),.01),projection=rng.normal(0,.22,(x.shape[1],128)),
               offset=rng.uniform(-1,1,128))
    design=hidden(x,model)
    def error(g,method):
        observed=records[g]
        predicted=forecast(observed["x"],observed["velocity"],model) if method=="learned" else observed[method]
        return np.linalg.norm(predicted-observed["target"],axis=1)
    best=None
    for regularization in (.1,1.,10.,40.):
        model["weights"]=np.linalg.solve(design.T@design+regularization*np.eye(design.shape[1]),
                                         design.T@(a["target"]-a["velocity"]))
        err=error("tune","learned")
        score=np.mean([err[records["tune"]["seed"]==s].mean() for s in seeds["tune"]])
        if best is None or score<best[0]:
            best=(score,regularization,model["weights"].copy())
    model["weights"]=best[2]
    np.savez_compressed(OUT/"six-tick-run.npz",**model)
    reports={}
    for g,ds in records.items():
        metrics={}
        for method in ("learned","velocity","hold"):
            err=error(g,method)
            metrics[method]=dict(mean=float(err.mean()),median=float(np.median(err)),
                stable_mean=float(err[ds["stable"]].mean()),by_game=[float(err[ds["seed"]==s].mean()) for s in seeds[g]])
        reports[g]=dict(cases=len(ds["x"]),same_shirt=int(ds["stable"].sum()),errors_metres=metrics)
    scores=reports["test"]["errors_metres"]
    beaten=sum(v<min(a,b) for v,a,b in zip(*(scores[m]["by_game"] for m in ("learned","velocity","hold")),strict=True))
    passed=(beaten>=3 and scores["learned"]["mean"]<min(scores["velocity"]["mean"],scores["hold"]["mean"]))
    save(OUT/"forecast.json",dict(groups=reports,ridge=best[1],test_matches_won=beaten,advance=passed,
                                   model=signature(OUT/"six-tick-run.npz")))
    print("Metres of error on four reserved expert fixtures",{k:round(v["mean"],3) for k,v in scores.items()},
          "better on",beaten,flush=True)


def main():
    seed_list=sorted(read(REF/"report.json")["seeds"])
    Random(73981).shuffle(seed_list)
    check(len(set(seed_list))==20,"Missing Hard reference games")
    seeds=dict(train=seed_list[:12],tune=seed_list[12:16],test=seed_list[16:])
    (OUT/"replays").mkdir(parents=True,exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),seeds=seeds,horizon=STEPS,
        source=signature(REF/"verified.json"),method="Replay the external Hard reference's actual 20 full matches. "
        "When an outfield defender is within 23 metres of their own-half opponent carrier, predict where that same "
        "shirt moves in the next 0.6 seconds using only current pitch geometry. Include switches of control and "
        "report stable-shirt error separately. Exclude play interrupted by a score or restart. Split by full match. "
        "Compare constant velocity and an existing calibrated held-heading forecast. Require smaller endpoint error "
        "than both on average and on at least three of four reserved games before independent native outcome tests."))
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(replay,seed_list))
    fit(seeds)


if __name__=="__main__":
    main()
