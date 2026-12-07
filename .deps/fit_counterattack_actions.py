"""Learn a first defensive action from matched four-second branches at midfield turnovers."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from random import Random

import numpy as np

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT
from counterattack_opening import describe, opening, ranked
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from match_store import load_match, save
from test_cover_behind_keeper import OUT as COVER, archives
from test_defender_before_keeper import OUT as DEFENDER
from test_first_time_regain_outlet import OUT as PRIOR
from test_loose_first_time_outlet import OUT as LOOSE
from test_selected_keeper_cover import OUT as KEEPER

OUT=PRIOR.parent/"first-defensive-action"
RECEIVER=json.loads((ROOT/"runs/tinker-imitation/opponent-pass-forecast/model.json").read_text())
ACTIONS=("screen","challenge","switch","tackle")
PENALTIES=(30,150,600)
THRESHOLDS=(1.5,3.,5.)


def splits():
    original=list(archives())
    Random(56281).shuffle(original)
    extra=[p for root in (COVER,DEFENDER,PRIOR,LOOSE,KEEPER) for d in sorted(root.glob("*/usual"))
           for p in sorted(d.glob("match-*.json"))]
    Random(83127).shuffle(extra)
    assert len(set(p.stem for p in original+extra))==len(original+extra)==280
    return dict(train=original[:100],validation=original[100:],test=extra[:60],hosted=extra[60:120])


def branch(env, keys, ids, game, t, key):
    from football_loop import state
    rows=game["decisions"];s=rows[t]["state"]
    start=float(s["ball"][0])*54.4
    carrier=s["possession"][1];first=None;advance=0.;regain=goal=box=stopped=False
    for age in range(40):
        action=key if age==0 else rows[t+age]["reply"]
        raw=env.step(ids[keys[action]])[0][0]
        if regain or stopped or goal:
            continue
        side=int(raw["ball_owned_team"]);n=int(raw["ball_owned_player"])
        goal=int(raw["score"][1])>s["score"][1]
        if goal or int(raw["game_mode"]) or list(raw["score"])!=s["score"]:
            stopped=not goal
            continue
        if side==0:
            regain=True
        elif side==1:
            x=float(raw["ball"][0])*54.4; y=float(raw["ball"][1])*83.6
            advance=max(advance,start-x)
            box=box or x< -37.9 and abs(y)<20.2
            if n!=carrier and first is None:
                first=[n,start-x]
    return dict(regain=int(regain),advance=round(advance,3),forward_pass=int(first is not None and first[1]>=3),
                receiver=first[0] if first else -1,box=int(box),goal=int(goal),stopped=int(stopped),
                end=state_hash(state(raw,12,game["features"])))


def scan(job):
    from football_loop import state
    stage,path=job
    dest=OUT/stage/path.name
    if dest.is_file():
        return json.loads(dest.read_text())
    game=load_match(path);rows=game["decisions"]
    starts={i:f for i,r in enumerate(rows[:-40]) if not r.get("target_comparison") and opening(rows,i)
            and (f:=describe(r["state"],r["reply"],RECEIVER))}
    records=[]
    if starts:
        with simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                raw=env.reset()[0]
                for i,r in enumerate(rows[:max(starts)+1]):
                    if i in starts:
                        f=starts[i];assert state(raw,12,game["features"])==r["state"];snapshot=env.get_state()
                        responses={}
                        for key in dict.fromkeys(f["options"].values()):
                            env.set_state(snapshot)
                            responses[key]=branch(env,keys,ids,game,i,key)
                        assert responses[r["reply"]]["end"]==state_hash(rows[i+40]["state"])
                        records.append(dict(seed=game["seed"],tick=i,**f,results=responses))
                        env.set_state(snapshot)
                    raw=env.step(ids[r["action"]])[0][0]
            finally:
                env.close()
    save(dest,records)
    return records


def value(a):
    return 14*a["regain"]-.7*a["advance"]-5*a["forward_pass"]-4*a["box"]-24*a["goal"]-4*a["stopped"]


def fit(records,penalty):
    models={}
    for name in ACTIONS:
        use=[r for r in records if name in r["options"] and r["options"][name]!=r["options"]["usual"]]
        if len(use)<50:
            continue
        x=np.array([r["x"] for r in use])
        y=np.array([value(r["results"][r["options"][name]])-value(r["results"][r["options"]["usual"]]) for r in use])
        mu=x.mean(0);scale=np.maximum(x.std(0),.08)
        z=np.clip((x-mu)/scale,-3,3);center=z.mean(0);a=z-center
        w=np.linalg.solve(a.T@a+penalty*np.eye(x.shape[1]),a.T@(y-y.mean()))
        models[name]=dict(bias=float(y.mean()-center@w),mean=mu.tolist(),scale=scale.tolist(),
                          weights=w.tolist(),examples=len(use))
    return models


def evaluate(records, models, threshold):
    counts=Counter();modes=Counter();base=Counter();chosen=Counter()
    for r in records:
        name,_=ranked(r,models,threshold)
        if name!="usual":
            modes[name]+=1
        for label,totals in (("usual",base),(name,chosen)):
            arm=r["results"][r["options"][label]]
            totals.update({k:arm[k] for k in ("regain","advance","forward_pass","box","goal","stopped")})
            totals["value"]+=value(arm)
        counts["next_receiver_forecast_checked"]+=r["results"][r["options"]["usual"]]["receiver"]>=0
        counts["next_receiver_forecast_correct"]+=r["receiver"]>=0 and r["results"][r["options"]["usual"]]["receiver"]==r["receiver"]
    return dict(n=len(records),changed=sum(modes.values()),choices=modes,usual=base,chosen=chosen,
                forecast=counts,gain=chosen["value"]-base["value"])


def eligible(score):
    a,b=score["chosen"],score["usual"]
    return (score["changed"]>=15 and score["gain"]>0 and a["regain"]>=b["regain"] and
            a["advance"]<=b["advance"] and a["goal"]<=b["goal"] and a["forward_pass"]<=b["forward_pass"])


def main():
    parts=splits()
    OUT.mkdir(exist_ok=True,parents=True)
    frozen_json(OUT/"study.json",dict(groups={k:list(map(str,ps)) for k,ps in parts.items()},
        receiver=RECEIVER,penalties=PENALTIES,thresholds=THRESHOLDS,method=
        "First opposing possession after a live attacking-half loss. Branch the original, a defender switch, "
        "a direction to the carrier's next touch, a direction to screen the likely forward receiver, and a slide "
        "within 4 m of a low ball. Only the first button changes, then replay the original inputs for 4 seconds. "
        "Regain +14, each metre of peak opponent progress -0.7, forward completion >=3m -5, box entry -4, "
        "goal against -24, other stoppage -4. Ridge predicts the advantage of changing that button. Choose "
        "on validation by value gain with at least 15 changes, no worse regains, opponent progress, progressive "
        "passes or goals. Require the same conditions on untouched test fixtures, then use a live contextual "
        "menu on separate hosted replays and independent full games."))
    data={}
    for stage in ("train","validation","test"):
        (OUT/stage).mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=4) as pool:
            data[stage]=[r for cases in pool.map(scan,[(stage,p) for p in parts[stage]]) for r in cases]
        print(stage,len(data[stage]),flush=True)
        if stage=="validation":
            options=[]
            for pen in PENALTIES:
                models=fit(data["train"],pen)
                for cut in THRESHOLDS:
                    score=evaluate(data[stage],models,cut)
                    options.append(dict(penalty=pen,threshold=cut,metrics=score))
            save(OUT/"validation.json",options)
            candidates=[o for o in options if eligible(o["metrics"])]
            if not candidates:
                print("No validation candidate.",flush=True)
                return
            best=max(candidates,key=lambda o:o["metrics"]["gain"])
            model=dict(receiver=RECEIVER,models=fit(data["train"],best["penalty"]),threshold=best["threshold"])
            save(OUT/"model.json",model)
        if stage=="test":
            score=evaluate(data[stage],model["models"],model["threshold"])
            save(OUT/"test.json",dict(passed=eligible(score),metrics=score))
            print("held out",eligible(score),score,flush=True)


if __name__=="__main__":
    main()
