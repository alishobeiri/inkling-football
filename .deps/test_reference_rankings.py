"""Test defensive ranking changes in full native medium matches before exposing them to Inkling."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from demonstration_context import measurements
from demonstration_scout import weights,scores
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_analysis import score_totals
from match_store import save
from player_context import ACTION_KEYS
from soft_defender import proposals

BASE=ROOT/"runs/tinker-imitation/scout-corrected-goal-search"
OUT=ROOT/"runs/tinker-imitation/defensive-reference-rankings/fit"


def play(job):
    seed,threshold=job
    path=OUT/f"games-{threshold}"/f"seed-{seed}.json"
    if path.exists():
        return json.loads(path.read_text())["score"]
    cfg=json.loads((BASE/"features.json").read_text())
    info=cfg["demonstration_scout"]
    params=weights(info["path"],info["sha256"])
    cfg["soft_defender"]={**json.loads((OUT/"model.json").read_text()),"minimum_gap":threshold}
    h=[];altered=0
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
             "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
             "render_resolution_x":960,"render_resolution_y":540})
        try:
            obs=env.reset()[0]
            for i in range(3001):
                s=state(obs,12,cfg)
                pair=None if threshold<0 else proposals(s,h,cfg)
                if pair is None:
                    k=ACTION_KEYS[int(scores(measurements(s,h),params).argmax())]
                else:
                    k=pair[1]
                    altered+=1
                h=(h+[dict(state=dict(score=s["score"]),reply=k)])[-4:]
                batch,_,done,_=env.step(ACTION_KEYS.index(k));obs=batch[0]
                assert done==(i==3000)
        finally:env.close()
    score=list(map(int,obs["score"]))
    save(path,dict(seed=seed,score=score,changes=altered))
    return score


def quality(stats):
    return stats["clean_wins"],-stats["goals_against"],stats["wins"],stats["goals_for"]


if __name__=="__main__":
    screen=list(range(4801,4813));confirm=list(range(4813,4837))
    thresholds=[-1,1.,2.5,4.]
    save(OUT/"match-design.json",dict(screen=screen,confirmation=confirm,thresholds=thresholds))
    for th in thresholds:
        (OUT/f"games-{th}").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name,seeds in (("screen",screen),("confirmation",confirm)):
            jobs=[(s,th) for s in seeds for th in thresholds]
            played=list(pool.map(play,jobs))
            rows={th:score_totals([sc for (_,t),sc in zip(jobs,played) if t==th]) for th in thresholds}
            save(OUT/f"{name}-scores.json",rows)
            print(name,rows,flush=True)
            if name=="screen":
                finalist=max((th for th in thresholds if th>=0),key=lambda th:quality(rows[th]))
                thresholds=[-1,finalist]
    if quality(rows[finalist])>quality(rows[-1]):
        cfg=json.loads((BASE/"features.json").read_text())
        cfg["soft_defender"]={**json.loads((OUT/"model.json").read_text()),"minimum_gap":finalist}
        folder=BASE/"reference-defensive-rankings";folder.mkdir(exist_ok=True)
        save(folder/"features.json",cfg);shutil.copyfile(BASE/"tactics.txt",folder/"tactics.txt")
