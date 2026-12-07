"""Replay the three recorded controllers, retaining actual reference labels and pre-action observations."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from effective_play import equivalent_to_hold, field_vector
from match_store import save
from player_context import ACTION_KEYS

OUT=ROOT/"runs/tinker-imitation/concession-risk/effective-play"
SOURCE=ROOT/"runs/training-reference/tamakeri-medium-comparison"
SOURCES=("reference","teacher-attack","teacher-defense")


def collect(job):
    from evaluate_inkling import SCENARIO,simulator_slot
    from football_loop import football,state
    seed,which=job;path=OUT/which/f"seed-{seed}.npz"
    if path.exists():return
    folder=SOURCE if which=="reference" else SOURCE/"by-possession"/which
    g=json.loads((folder/f"seed-{seed}.json").read_text())
    actions=np.asarray(g["actions"],int)
    assert len(actions)==3001
    keep=np.ones(len(actions),bool);soft={}
    if which!="reference":
        keep=np.asarray(g["phases"])==g["teacher_side"]
        with np.load(folder/f"seed-{seed}.npz") as a:
            soft=dict(zip(a["ticks"],a["logits"]))
            assert keep[a["ticks"]].all() and np.all(actions[a["ticks"]]==a["logits"].argmax(axis=1))
    xs=[];holds=[];ys=[];labels=[];ticks=[];h=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set="default",render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for t,k in enumerate(actions):
                s=state(raw,12,{"demonstration_context":True})
                if keep[t] and s["mode"]=="normal":
                    rows=h+[dict(state=s)]
                    xs.append(field_vector(rows,len(h)));holds.append(equivalent_to_hold(s))
                    target=np.zeros(19,dtype=np.float32);target[k]=1
                    if t in soft:
                        z=soft[t];q=np.exp((z-z.max())/1.25)
                        target=.65*target+.35*q/q.sum()
                    labels.append(target);ys.append(k);ticks.append(t)
                h=(h+[dict(state=s,reply=ACTION_KEYS[k])])[-7:]
                new,_,done,_=env.step(int(k));raw=new[0];assert done==(t==3000)
            assert list(map(int,raw["score"]))==g["score"]
        finally:env.close()
    tmp=path.with_suffix(".partial.npz")
    np.savez_compressed(tmp,x=np.stack(xs),hold=np.stack(holds),native=np.stack(labels),y=np.array(ys,np.int8),
        ticks=np.array(ticks,np.int16),score=g["score"])
    tmp.replace(path)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    design=dict(train=list(range(8201,8229)),tune=list(range(8229,8235)),test=list(range(8235,8241)),sources=SOURCES,
        label="Keep the teacher's actual native input. Where its full ranking was recorded, mix 65% demonstrated action with 35% temperature-1.25 legal ranking. Use all three trajectories per seed in the same split. Exclude the Inkling-controlled phase of each hybrid. Input is available before the current button, and includes recent executed controls from either actor. Score qualification always uses new seeds.")
    save(OUT/"learning-design.json",design)
    for k in SOURCES:(OUT/k).mkdir(exist_ok=True)
    jobs=[(s,k) for s in range(8201,8241) for k in SOURCES]
    with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(collect,jobs))
    print("Replayed all 120 complete trajectories.",flush=True)
