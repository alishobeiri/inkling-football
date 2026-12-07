"""Tune a defensive opinion in native medium matches and freeze its coefficients for Inkling."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from defensive_preferences import alternatives
from demonstration_context import measurements
from demonstration_scout import weights,scores
from match_analysis import score_totals
from match_store import save
from player_context import ACTION_KEYS,system_prompt

BASE=ROOT/"runs/tinker-imitation/scout-corrected-goal-search"
OUT=BASE/"competing-defensive-actions"
ROUND_SEEDS=[list(range(4201,4211)),list(range(4211,4223)),list(range(4223,4247))]


def game(job):
    from evaluate_inkling import simulator_slot,SCENARIO
    from football_loop import football,state
    seed,coeff=job;cfg=json.loads((BASE/"features.json").read_text())
    info=cfg["demonstration_scout"];params=weights(info["path"],info["sha256"])
    hist=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            raw=env.reset()[0]
            for tick in range(3001):
                s=state(raw,12,cfg);f=measurements(s,hist)
                v=scores(f,params)
                v,_=alternatives(s,f,v,coeff)
                choice=int(v.argmax())
                hist=(hist+[dict(state=dict(score=s["score"]),reply=ACTION_KEYS[choice])])[-4:]
                batch,_,done,_=env.step(choice);raw=batch[0]
                assert done==(tick==3000)
            return list(map(int,raw["score"]))
        finally:env.close()


def ranking(row):
    t=row["stats"]
    return (t["goals_against"],-t["clean_wins"],-t["wins"],-t["goals_for"])


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    save(OUT/"design.json",dict(rounds=ROUND_SEEDS, policy="offline defensive action proposals", 
         objective="minimize goals conceded; break ties by clean wins, wins, then goals scored"))
    rng=np.random.default_rng(431)
    zero=np.zeros(8)
    centre=zero
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,seeds in enumerate(ROUND_SEEDS):
            if i==0:
                initial=np.array([.8,.8,.2,.4,-.4,.2,-.2,.1])
                proposals=[zero,initial,*[initial+rng.normal(0,1.25,8) for _ in range(6)]]
            elif i==1:
                proposals=[zero,centre,*[centre+rng.normal(0,.8,8) for _ in range(5)]]
            else:
                # Only the already selected finalist is compared to the unchanged action estimator.
                proposals=[zero,centre]
            coefficients=list(dict.fromkeys(tuple(np.round(c,4)) for c in proposals))
            path=OUT/f"round-{i+1}.json"
            if path.exists():
                rows=json.loads(path.read_text())
            else:
                jobs=[(s,c) for c in coefficients for s in seeds]
                played=list(pool.map(game,jobs))
                rows=[]
                for j,c in enumerate(coefficients):
                    games=played[j*len(seeds):(j+1)*len(seeds)]
                    rows.append(dict(coefficients=c,scores=games,stats=score_totals(games)))
                rows.sort(key=ranking);save(path,rows)
            assert {tuple(r["coefficients"]) for r in rows}==set(coefficients)
            if i<2:centre=np.array(rows[0]["coefficients"])
            print("Offline round",i+1,[(r["stats"]["goals_against"],r["stats"]["clean_wins"],r["stats"]["goals_for"]) for r in rows],flush=True)
    if not centre.any():
        print("The original defensive estimates won both training screens.",flush=True)
        sys.exit(0)
    cfg=json.loads((BASE/"features.json").read_text())
    advice=("You control @. Two football approaches disagree in this situation. The buttons are in fixed control order. "
            "When defending, intercept if reachable; otherwise get between the carrier and goal. "
            "On a regain under pressure use an open outlet or clear upfield. Choose one native button.")
    cfg["defensive_preferences"]=dict(coefficients=centre.tolist(),system=system_prompt(12,"11_vs_11_stochastic",1,advice))
    save(OUT/"features.json",cfg)
    shutil.copyfile(BASE/"tactics.txt",OUT/"tactics.txt")
