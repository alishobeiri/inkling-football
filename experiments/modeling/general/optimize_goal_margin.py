"""Tune the relative cost of football buttons directly on goals scored and conceded in native matches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from demonstration_context import measurements
from demonstration_scout import scores,weights
from match_analysis import score_totals
from match_store import save
from player_context import ACTION_KEYS

RUN=ROOT/"runs/tinker-imitation"
BUTTONS=("s","h","l","p","r","R","t")


def game(job):
    from evaluate_inkling import SCENARIO,simulator_slot
    from football_loop import football,state
    seed,config,delta=job
    cfg={"demonstration_scout":config}
    params=weights(config["path"],config["sha256"])
    offset=np.zeros(19,dtype=np.float32)
    for key,val in zip(BUTTONS,delta):
        offset[ACTION_KEYS.index(key)]=val
    history=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            obs=env.reset()[0]
            for tick in range(3001):
                s=state(obs,12,cfg)
                action=int((scores(measurements(s,history),params)+offset).argmax())
                history=(history+[dict(state=s,reply=ACTION_KEYS[action])])[-4:]
                batch,_,done,_=env.step(action)
                obs=batch[0]
                assert done==(tick==3000)
            return list(map(int,obs["score"]))
        finally:
            env.close()


def optimize(name):
    base=RUN/name
    out=RUN/(name+"-goal-search");out.mkdir(exist_ok=True)
    config=json.loads((base/"features.json").read_text())["demonstration_scout"]
    rng=np.random.default_rng(194)
    centre=np.zeros(len(BUTTONS))
    # Separate random seeds across proposals, screening rounds, and final confirmation.
    rounds=[list(range(3301,3307)),list(range(3311,3317)),list(range(3321,3333))]
    save(out/"design.json",dict(base=name,buttons=BUTTONS,rounds=rounds,objective="mean full-match goal difference"))
    leaders=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,seeds in enumerate(rounds):
            path=out/f"round-{i+1}.json"
            if i<2:
                noise=rng.normal(size=(4,len(BUTTONS)))*(.95 if i==0 else .55)
                proposals=[np.zeros(len(BUTTONS)),centre,*[centre+d for d in noise],*[centre-d for d in noise]]
            else:
                proposals=[np.zeros(len(BUTTONS)),*leaders]
            unique=list(dict.fromkeys(tuple(np.round(p,4)) for p in proposals))
            if path.exists():
                records=json.loads(path.read_text())
                assert {tuple(x["bias"]) for x in records}==set(unique)
            else:
                jobs=[(s,config,p) for p in unique for s in seeds]
                raw=list(pool.map(game,jobs))
                records=[]
                for j,delta in enumerate(unique):
                    played=raw[j*len(seeds):(j+1)*len(seeds)]
                    stats=score_totals(played)
                    records.append(dict(bias=delta,scores=played,stats=stats,
                                        goal_difference=stats["goals_for"]-stats["goals_against"]))
                records.sort(key=lambda r:r["goal_difference"],reverse=True)
                save(path,records)
            centre=np.array(records[0]["bias"])
            leaders.extend([r["bias"] for r in records[:2]])
            print("Round",i+1,records[0]["stats"],flush=True)
    with np.load(ROOT/config["path"]) as a:
        coefficients=dict(a)
    for key,shift in zip(BUTTONS,centre):
        coefficients["b3"][ACTION_KEYS.index(key)]+=shift
    target=out/"scout.npz"
    np.savez_compressed(target,**coefficients)
    save(out/"features.json",{"demonstration_scout":dict(path=str(target.relative_to(ROOT)),
        sha256=sha256(target.read_bytes()).hexdigest())})
    shutil.copyfile(base/"tactics.txt",out/"tactics.txt")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("base")
    optimize(parser.parse_args().base)
