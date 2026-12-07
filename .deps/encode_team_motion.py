"""Reconstruct player motion for recorded demonstrations and correction games."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from player_context import ACTION_KEYS
from team_motion import observe

RUN=ROOT/"runs/tinker-imitation"
REFERENCE=ROOT/"runs/training-reference/tamakeri-medium"


def encode(job):
    collection,seed=job
    filename=f"seed-{seed}.npz"
    dest=RUN/"motion"/collection/filename
    if dest.exists():return
    with np.load(RUN/collection/filename) as a:
        labels=a["y"]
        if collection=="observations":
            r=json.loads((REFERENCE/f"seed-{seed}.json").read_text())
            actions=r["actions"];score=r["score"]
        else:
            actions=a["executed"];score=a["score"].tolist()
    h=[];x=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            obs=env.reset()[0]
            for tick,action in enumerate(actions):
                s=state(obs,12,{"demonstration_context":True})
                f=observe(s,h);x.append(list(f.values()))
                h=(h+[dict(state=s,reply=ACTION_KEYS[action])])[-4:]
                batch,_,done,_=env.step(int(action));obs=batch[0]
                assert done==(tick==3000)
            assert list(obs["score"])==score and len(labels)==len(x)
        finally:
            env.close()
    temp=dest.with_suffix(".pending.npz")
    np.savez_compressed(temp,x=np.array(x,dtype=np.float32),y=labels,fields=np.array(list(f)))
    temp.replace(dest)
    print(collection,seed,flush=True)


if __name__=="__main__":
    jobs=[]
    for collection in sys.argv[1:]:
        if collection=="observations":
            split=json.loads((REFERENCE/"imitation-split.json").read_text())
            seeds=split["training"]+split["validation"]
        else:
            seeds=json.loads((RUN/collection/"design.json").read_text())["seeds"]
        (RUN/"motion"/collection).mkdir(parents=True,exist_ok=True)
        jobs.extend((collection,s) for s in seeds)
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(encode,jobs))
