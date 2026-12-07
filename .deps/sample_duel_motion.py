"""Try all eight first steps on the same native state and record what happens over 1.5 seconds."""
from functools import lru_cache
from math import dist
from pathlib import Path
import json
import sqlite3
import sys

import numpy as np

from audit_running_balls import fixtures
from branch_box_approach import CACHE,PARENT,ROOT,SCENARIO
from branch_return_run import collect
from duel_forecast import features,in_range
from evaluate_inkling import DecisionCache,simulator_slot
from learn_carrier_turn import OUT as TURNS
from match_store import load_match,save
from phase_controls import keys_for,native_controls,options
from player_context import messages_at
from sampling_protocol import policy_id
from tactical_context import KEYS,xy

OUT=TURNS/"forecast-next-touch"
HORIZON=15


def split():
    files=sorted(fixtures(),key=lambda p:int(p.stem.split("-")[-1]))
    select=files[2::4]
    others=[p for p in files if p not in select]
    calibration=others[::6]
    return dict(fit=[p for p in others if p not in calibration],calibrate=calibration,select=select)


def samples(rows):
    ticks=[]
    for i,r in enumerate(rows[:-HORIZON]):
        if (not ticks or i-ticks[-1]>=10) and in_range(r["state"]):
            ticks.append(i)
    return ticks


def threatening(previous,s):
    if previous["possession"][0]!=1 or s["possession"][0]!=-1:
        return False
    x,y=xy(s["ball"])
    vx,vy=xy(s["ball_direction"])
    return vx*54.4<-.95 and 0<(1+x)/-vx<25 and abs((y+(-1-x)*vy/vx)*54.4)<4.7


def engine(path,group):
    from football_loop import football,state
    g=load_match(path)
    rows,fs=g["decisions"],g["features"]
    seed=g["seed"]
    cp=(PARENT/"sampler-checkpoint.txt").read_text().strip()
    assert (path.parent/"sampler-checkpoint.txt").read_text().strip()==cp
    name,ids,_=native_controls(*options(fs))
    actions=keys_for(*options(fs))
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=4096)
    def choose(system,obs):
        q=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),obs)).fetchone()
        if q:
            return json.loads(q[0])["key"]
        print(json.dumps([system,obs]),flush=True)
        return json.loads(input())
    points=set(samples(rows))
    xs,labels,baseline,ticks=[],[],[],[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set=name,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for i,r in enumerate(rows):
                if i in points:
                    original=state(raw,12,fs)
                    assert original==r["state"]
                    snap=env.get_state()
                    observations={}
                    for key in dict.fromkeys([r["reply"],*KEYS]):
                        env.set_state(snap)
                        initial_x=original["ball"][0]
                        farthest=0.
                        regained=threat=False
                        gap=12.
                        old=original
                        history=rows[max(0,i-90):i].copy()
                        for j in range(HORIZON):
                            if key==r["reply"]:
                                k=rows[i+j]["reply"]
                            else:
                                history.append(dict(state=old,frame=i+j))
                                if j:
                                    a,b=messages_at(dict(g,decisions=history),len(history)-1)
                                    k=choose(a["content"],b["content"])
                                else:
                                    k=key
                                history[-1].update(reply=k,action=actions[k])
                            batch,_,done,_=env.step(ids[actions[k]])
                            assert not done
                            s=state(batch[0],12,fs)
                            if key==r["reply"]:
                                assert s==rows[i+j+1]["state"]
                            if s["score"]!=original["score"]:
                                threat |= s["score"][1]>original["score"][1]
                                break
                            if s["mode"]!="normal":
                                break
                            threat |= threatening(old,s)
                            if s["possession"][0]==0:
                                regained=True
                                gap=0.
                                break
                            farthest=max(farthest,(initial_x-s["ball"][0])*54.4)
                            gap=min(gap,dist(xy(s["ours"][original["active"]]),xy(s["ball"]))*54.4)
                            old=s
                        observations[key]=[int(regained),int(threat),min(20,farthest)/10,gap/5]
                    env.set_state(snap)
                    ticks.append(i)
                    xs.append(features(original))
                    labels.append([observations[k] for k in KEYS])
                    baseline.append(observations[r["reply"]])
                raw=env.step(ids[r["action"]])[0][0]
            assert state(raw,12,fs)==g["final_state"]
        finally:
            env.close()
            db.close()
    target=OUT/group/path.name.replace("match-","seed-")
    tmp=target.with_suffix(".partial.npz")
    np.savez_compressed(tmp,ticks=ticks,x=np.asarray(xs,np.float32),y=np.asarray(labels,np.float32),baseline=baseline)
    tmp.replace(target.with_suffix(".npz"))
    save(target,dict(records=[],sampled=len(ticks)))


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    splits=split()
    save(OUT/"design.json",dict(sets={k:[p.name for p in paths] for k,paths in splits.items()},method=
        "Fit and calibrate on 100 and 20 disjoint baseline matches. Sample a close approach every ten ticks at most. "
        "From exactly the same state, try every first direction and then resume the hosted checkpoint. "
        "Within 1.5 seconds record our next possession, any fast goalbound release (or goal against), "
        "metres advanced toward our goal and minimum separation. Scores and opponent trajectories remain hidden "
        "when Inkling chooses. Check action-conditioned predictions on 20 unseen match seeds. "
        "Select using 40 further archived fixtures and validate using 60 separate fixtures before full matches."))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        for group in ("fit","calibrate"):
            collect(splits[group],group,cache,OUT,__file__)
            print(group,sum(json.loads(p.read_text())["sampled"] for p in (OUT/group).glob("seed-*.json")),flush=True)
    finally:
        cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
