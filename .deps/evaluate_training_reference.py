"""Measure a public competition policy as an offline demonstration source on medium."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/".deps/reference-api"),str(ROOT/".deps/kaggle-football-reference"),str(ROOT)]
import numpy as np
from agent import Agent
from kaggle_environments.envs.football.helpers import GameMode, PlayerRole, sticky_index_to_action
from gfootball import env as football
from evaluate_inkling import simulator_slot
from match_store import save


def run(job):
    folder,seed=job
    target=folder/f"seed-{seed}.json"
    if target.exists():return
    np.random.seed(seed)
    actor=Agent()
    count=Counter()
    frames=0
    with simulator_slot():
        env=football.create_environment(env_name="11_vs_11_stochastic",representation="raw",
            other_config_options={"game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
                                  "render_resolution_x":960,"render_resolution_y":540})
        try:
            obs=env.reset()[0]
            done=False
            while not done:
                converted=dict(obs)
                converted["sticky_actions"]={a for a,b in zip(sticky_index_to_action,obs["sticky_actions"]) if b}
                converted["game_mode"]=GameMode(obs["game_mode"])
                for name in ("left_team_roles","right_team_roles"):
                    converted[name]=[PlayerRole(i) for i in obs[name]]
                key=actor.act(converted)
                count[key.name]+=1
                nxt,_,done,_=env.step(key.value)
                obs=nxt[0]
                frames+=1
        finally:env.close()
    assert frames==3001
    score=list(map(int,obs["score"]))
    save(target,dict(agent="external Kaggle reference, not Inkling",source_commit="35e5bf98f0f0305a009e65d799eda38ad99ddfa4",
                     difficulty="medium",seed=seed,frames=frames,score=score,actions=dict(count)))
    print(seed,score,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path);p.add_argument("seeds",nargs="+",type=int)
    a=p.parse_args();a.folder.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(run,[(a.folder,s) for s in a.seeds]))
