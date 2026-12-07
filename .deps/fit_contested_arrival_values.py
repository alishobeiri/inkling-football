"""Learn which approaches benefit from requesting the ground pass or easing off sprint."""
from concurrent.futures import ProcessPoolExecutor
import json
from random import Random
import sys

import numpy as np

from compare_clean_defenses import frozen_json
from contested_arrival_value import measurements
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from first_time_regain_outlet import choice
from match_store import load_match,save
from test_cover_behind_keeper import OUT as COVER,archives
from test_defender_before_keeper import OUT as DEFENDER
from test_first_time_regain_outlet import OUT as PARENT

OUT=PARENT.parent/"learned-arrivals"
BUTTONS=("p","R")
PENALTIES=(10,60,300)
THRESHOLDS=(1,3,5)


def sources():
    excluded={p.split("/")[-1] for p in json.loads((PARENT/"design.json").read_text())["archives"]}
    original=[p for p in archives() if p.name not in excluded]
    Random(37254).shuffle(original)
    reserved=[p for root in (COVER,DEFENDER) for stage in ("development","confirmation")
              for p in sorted((root/stage/"usual").glob("match-*.json"))]
    assert len({p.name for p in original+reserved})==len(original)+len(reserved)==160
    return dict(train=original[:70],validation=original[70:],test=reserved)


def play_arm(env,ids,keys,initial,rs,t,button,fs):
    from football_loop import state
    ours=opponents=0;live=True;end=None
    for age in range(20):
        key=button if age==0 else rs[t+age]["reply"]
        raw=env.step(ids[keys[key]])[0][0]
        owner=int(raw["ball_owned_team"])
        live=live and int(raw["game_mode"])==0 and list(raw["score"])==initial["score"]
        if live:
            ours+=owner==0
            opponents+=owner==1
        if age==19:
            end=state(raw,12,fs)
    return dict(own=ours,their=opponents,end=state_hash(end))


def label(job):
    from football_loop import state
    stage,path=job;dest=OUT/stage/path.name
    if dest.exists():
        return json.loads(dest.read_text())
    g=load_match(path);rs=g["decisions"];fs=g["features"];seeds=[]
    for i,r in enumerate(rs[:-30]):
        if r.get("target_comparison") or (seeds and i-seeds[-1]<25):
            continue
        if choice(rs,i,r["reply"],"early"):
            seeds.append(i)
    starts=set(Random(g["seed"]+810021).sample(seeds,min(12,len(seeds))))
    records=[]
    if starts:
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0]
                for i,r in enumerate(rs[:max(starts)+1]):
                    if i in starts:
                        s=state(raw,12,fs);assert s==r["state"];snap=env.get_state()
                        x=measurements(rs,i,r["reply"]);assert x is not None
                        keys_to_try=[r["reply"],"p","5"]
                        if "sprint" in s["sticky"]:
                            keys_to_try.append("R")
                        arms={}
                        for button in dict.fromkeys(keys_to_try):
                            env.set_state(snap)
                            arms[button]=play_arm(env,ids,keys,s,rs,i,button,fs)
                        assert arms[r["reply"]]["end"]==state_hash(rs[i+20]["state"])
                        records.append(dict(seed=g["seed"],tick=i,base=r["reply"],x=x,arms=arms))
                        env.set_state(snap)
                    raw=env.step(ids[r["action"]])[0][0]
            finally:
                env.close()
    save(dest,records);return records


def fit(rs,key,pen):
    use=[r for r in rs if key in r["arms"] and r["base"]!=key]
    x=np.array([r["x"] for r in use]);center=x.mean(0);sd=np.maximum(x.std(0),.15)
    x=np.clip((x-center)/sd,-3,3)
    def net(z):
        return z["own"]-z["their"]
    y=np.array([net(r["arms"][key])-net(r["arms"][r["base"]]) for r in use])
    mu=x.mean(0);a=x-mu
    w=np.linalg.solve(a.T@a+pen*np.eye(x.shape[1]),a.T@(y-y.mean()))
    return dict(bias=float(y.mean()-mu@w),weights=w.tolist(),mean=center.tolist(),scale=sd.tolist(),n=len(use))


def evaluate(rs,models,cut):
    by_game={};actions={k:0 for k in BUTTONS};own=their=0
    for r in rs:
        best=r["base"];value=cut
        x=np.array(r["x"])
        for k,m in models.items():
            if k not in r["arms"] or k==r["base"]:
                continue
            est=m["bias"]+np.clip((x-m["mean"])/m["scale"],-3,3)@m["weights"]
            if est>=value:
                best=k;value=est
        a=r["arms"][best];b=r["arms"][r["base"]]
        du=a["own"]-b["own"];dv=a["their"]-b["their"];own+=du;their+=dv
        by_game[r["seed"]]=by_game.get(r["seed"],0)+du-dv
        if best!=r["base"]:
            actions[best]+=1
    vals=np.array(list(by_game.values()))
    draw=np.random.default_rng(48436).choice(vals,(3000,len(vals)),replace=True).sum(1)
    return dict(positions=len(rs),games=len(by_game),changes=actions,own_delta=own,their_delta=their,
                net=own-their,lower=float(np.quantile(draw,.025)))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    groups=sources()
    frozen_json(OUT/"design.json",dict(groups={k:[str(p) for p in ps] for k,ps in groups.items()},method=
        "Choose up to twelve prospective contested balls per independent game without requiring our team to regain "
        "possession. The current policy must have a different button from an early ground pass and a visible outfield "
        "outlet. Restore each state and change only the opening native button to a short pass, idle, or release sprint "
        "when sprint is actually held. Use the same archived subsequent inputs and score our controlled minus opposing "
        "controlled ticks in two seconds before any stoppage. Fit ridge action advantages on 70 separate games, tune "
        "shrinkage and minimum predicted advantage on 30 others. Require at least 12 changed decisions plus improved "
        "net control, no decrease in own ticks and no extra opposing control on validation. Freeze before opening "
        "the 60 held-out matches. Require the same criteria and a positive lower match-bootstrap bound on reserved "
        "positions before exposing the ranking to hosted Inkling. Full-game goal and qualification gates still apply."))
    data={}
    for split,paths in groups.items():
        (OUT/split).mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=3) as pool:
            data[split]=[r for block in pool.map(label,[(split,p) for p in paths]) for r in block]
        print(split,len(data[split]),flush=True)
        if split=="validation":
            trials=[];candidates=[]
            for pen in PENALTIES:
                m={k:fit(data["train"],k,pen) for k in BUTTONS}
                for cut in THRESHOLDS:
                    e=evaluate(data[split],m,cut);trials.append(dict(penalty=pen,cut=cut,**e))
                    if sum(e["changes"].values())>=12 and e["own_delta"]>=0 and e["their_delta"]<=0 and e["net"]>0:
                        candidates.append((e["net"],pen,cut,m))
            save(OUT/"validation.json",trials)
            if not candidates:
                print("No validation candidate",flush=True)
                return
            _,pen,cut,m=max(candidates,key=lambda v:v[:3])
            config=dict(minimum=cut,penalty=pen,actions=m)
            frozen_json(OUT/"model.json",config)
        if split=="test":
            e=evaluate(data[split],m,cut)
            passed=sum(e["changes"].values())>=12 and e["own_delta"]>=0 and e["their_delta"]<=0 and e["lower"]>0
            save(OUT/"test.json",dict(passed=passed,**e));print("held out",passed,e,flush=True)


if __name__=="__main__":
    main()
