"""Forecast the next half-second of ball travel while a Hard opponent still has it."""
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path

import numpy as np

from compare_clean_defenses import frozen_json
from fit_crowded_regain_warning import fixtures as earlier_games
from hard_evals import TRIALS, check, read, signature
from learn_where_a_strong_defender_runs import hidden
from match_store import load_match, save
from replay_box_entry_choices import fixtures
from shot_preparation import M, metres


OUT = TRIALS/"anticipating-the-opponents-ball-v1"
STEPS = 6


def features(rows,t):
    s = rows[t]["state"]
    side,carrier = s["possession"]
    if side != 1 or not carrier or s["mode"] != "normal" or s["ball"][0] > 0 or s["ball"][2] > 1.8:
        return
    bx,by = metres(s["ball"])
    sign = 1 if by >= 0 else -1
    def relative(pos):
        x,y = metres(pos)
        return [x-bx,(y-by)*sign]
    def reflected(pos):
        x,y = metres(pos)
        return [x,y*sign]
    velocity = reflected(s["ball_direction"])
    motion = reflected(s["theirs_direction"][carrier])
    x = [bx+M,abs(by),s["ball"][2],s["ball_direction"][2],*velocity,*motion,
         *relative(s["theirs"][carrier]),*relative(s["ours"][0]),int(s["active"]==0)]
    for back in (1,3,6):
        previous = rows[max(0,t-back)]["state"]
        live = previous["score"] == s["score"] and previous["mode"] == "normal" and t >= back
        if not live:
            previous = s
        x.extend([float(live),float(previous["possession"]==[1,carrier]),
                  *relative(previous["ball"]),*relative(previous["theirs"][carrier])])
    for team,exclude in (("ours",{0}),("theirs",{0,carrier})):
        nearest = sorted((dist(metres(p),(bx,by)),j) for j,(p,on) in enumerate(zip(s[team],s[team+"_active"]))
                         if on and j not in exclude)[:3]
        if len(nearest)<3:
            return
        for _,j in nearest:
            x.extend(relative(s[team][j])+reflected(s[team+"_direction"][j]))
    x += relative(s["ours"][s["active"]])+reflected(s["ours_direction"][s["active"]])
    return x, sign, np.array(velocity)*STEPS, np.array(motion)*STEPS


def examples(path):
    game=load_match(path)
    rows=game["decisions"]
    states=[r["state"] for r in rows]+[game["final_state"]]
    out=[]
    for t in range(game["seed"]%4,len(rows)-STEPS+1,4):
        item=features(rows,t)
        if item is None:
            continue
        x,sign,linear,carrier=item
        s=states[t]
        last=t+STEPS
        # A new kickoff or a free kick moves the ball, so end at its last in-play position.
        last=next((i-1 for i in range(t+1,last+1) if states[i]["mode"]!="normal" or states[i]["score"]!=s["score"]),last)
        a,b=metres(s["ball"]),metres(states[last]["ball"])
        out.append((x,linear,carrier,[b[0]-a[0],(b[1]-a[1])*sign],game["seed"],
                    last==t+STEPS and states[last]["possession"]==s["possession"],a[0]+M<=24))
    return out


def predict(x,motion,model):
    return np.asarray(motion)+hidden(np.atleast_2d(x),model)@model["weights"]


def fit(ds):
    x,base,y=ds["x"],ds["carrier"],ds["y"]
    rng=np.random.default_rng(215392)
    model=dict(mean=x.mean(0),scale=x.std(0).clip(.05),projection=rng.normal(0,.15,(x.shape[1],96)),offset=rng.uniform(-1,1,96))
    z=hidden(x,model)
    procedures={}
    for penalty in (3.,30.,150.):
        w=np.ones(len(y))
        for _ in range(4):
            weights=np.linalg.solve(z.T@(w[:,None]*z)+np.eye(z.shape[1])*penalty,z.T@(w[:,None]*(y-base)))
            error=np.linalg.norm(base+z@weights-y,axis=1)
            w=1/np.maximum(1,error/1.6)
        procedures[penalty]=dict(**model,weights=weights)
    return procedures


def grade(d,model):
    pred=predict(d["x"],d["carrier"],model)
    result={}
    for key,mask in (("all",np.ones(len(pred),bool)),("within_24m",d["danger"]),("same_carrier",d["same"]),
                     ("other_outcome",~d["same"])):
        errors={k:np.linalg.norm(v[mask]-d["y"][mask],axis=1) for k,v in
                (("learned",pred),("ball_velocity",d["linear"]),("carrier_velocity",d["carrier"]))}
        result[key]=dict(samples=int(mask.sum()),mean_m={k:float(v.mean()) for k,v in errors.items()},
                         median_m={k:float(np.median(v)) for k,v in errors.items()})
    return result


def main():
    old=earlier_games(); contemporary=fixtures()
    groups=dict(train=old["train"],tune=old["tune"],older_test=old["held"],public=contemporary["public"],archived=contemporary["archived"])
    names=[p.name for paths in groups.values() for p in paths]
    check(len(names)==len(set(names))==340,"Overlapping ball forecasting games")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),fixtures={k:[p.name for p in ps] for k,ps in groups.items()},
        method="Forecast the horizontal ball displacement over the next 0.6 seconds while the rival outfielder owns a low "
        "ball in our half. Sample every fourth tick, with an offset per match, including passes, tackles and shots. End "
        "at the last in-play ball coordinate if a restart intervenes. Use only current and past public observations. "
        "Fit robust regression to the departure from the carrier's straight-line velocity. Select ridge on 40 unseen "
        "tuning fixtures by mean error within 24 metres of goal. Require lower mean error than carrying the current "
        "ball or carrier velocity forward, both overall and in that danger zone, on all three separate test groups."))
    passed=True
    with ProcessPoolExecutor(3) as pool:
        for group,paths in groups.items():
            dest=OUT/(group+"-samples.npz")
            if not dest.exists():
                rows=[r for part in pool.map(examples,paths) for r in part]
                columns=dict(zip(("x","linear","carrier","y","seed","same","danger"),map(np.asarray,zip(*rows)),strict=True))
                tmp=dest.with_suffix(".writing.npz");np.savez_compressed(tmp,**columns);tmp.replace(dest)
            with np.load(dest) as data:
                d={k:data[k] for k in data.files}
            if group=="train":
                options=fit(d)
                continue
            if group=="tune":
                penalty=min(options,key=lambda p:grade(d,options[p])["within_24m"]["mean_m"]["learned"])
                model=options[penalty]
                np.savez_compressed(OUT/"ball-forecast.npz",**model)
            report=grade(d,model)
            save(OUT/(group+"-scorecard.json"),report)
            if group!="tune":
                for tag in ("all","within_24m"):
                    e=report[tag]["mean_m"]
                    passed &= e["learned"]<min(e["ball_velocity"],e["carrier_velocity"])
            print(group,report["within_24m"],flush=True)
    save(OUT/"decision.json",dict(test_positioning=bool(passed),seconds=STEPS/10,ridge=penalty))


if __name__=="__main__":
    main()
