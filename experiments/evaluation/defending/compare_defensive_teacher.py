"""Measure the offline football teacher and frozen Inkling on identical medium opponents."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluate_tamakeri import evaluate
from match_analysis import score_totals
from match_store import load_match,save
from passing_reward import passing_stats

BASE=ROOT/"runs/tinker-imitation/concession-risk/clearance-heading/confirmation/usual"
OUT=ROOT/"runs/training-reference/tamakeri-medium-comparison"
SEEDS=list(range(8201,8241))


def characterize(game):
    rows=game["decisions"];counts=Counter()
    for r in rows:
        s=r["state"];side=s["possession"][0];x,y,z=s["ball"]
        counts["our_possession_ticks"]+=side==0;counts["opponent_possession_ticks"]+=side==1
        counts["opponent_central_box_ticks"]+=s["mode"]=="normal" and side==1 and (1+x)*54.4<16.5 and abs(y)*83.6<14
    counts.update(passing_stats(game));return counts


def audit(seed):
    from evaluate_inkling import SCENARIO,simulator_slot
    from football_loop import football,state
    from player_context import ACTIONS
    teacher=json.loads((OUT/f"seed-{seed}.json").read_text());g=load_match(BASE/f"match-{seed}.json")
    assert teacher["seed"]==g["seed"]==seed and teacher["frames"]==g["frames"]==len(teacher["actions"])==3001
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set="default",render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0];rows=[]
            for t,k in enumerate(teacher["actions"]):
                s=state(raw,1);rows.append(dict(state=s,frame=t,action=ACTIONS[k]))
                obs,_,done,_=env.step(k);raw=obs[0];assert done==(t==3000)
            end=state(raw,1);assert end["score"]==teacher["score"]
        finally:env.close()
    other=dict(decisions=rows,frames=3001,final_state=end)
    return dict(seed=seed,teacher=teacher["score"],inkling=g["score"],teacher_play=characterize(other),inkling_play=characterize(g))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    if "--audit" not in sys.argv:
        save(OUT/"design.json",dict(seeds=SEEDS,source="YuriCat/TamakEriFever 1679 offline reference",
             comparison="The same forty medium opponents as the frozen Inkling control. Record real buttons, replay scores and compare completed passes, possession and central box access. Reference matches never count toward Inkling qualification."))
        with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(partial(evaluate,output=OUT),SEEDS))
        subprocess.run([str(ROOT/".football/bin/python"),"-u",__file__,"--audit"],check=True)
    else:
        with ProcessPoolExecutor(max_workers=3) as pool:rows=list(pool.map(audit,SEEDS))
        result={}
        for m in ("inkling","teacher"):
            counts=Counter()
            for r in rows:counts.update(r[m+"_play"])
            result[m]=dict(**score_totals([r[m] for r in rows]),play=counts)
        save(OUT/"comparison.json",dict(results=result,games=rows));print(result,flush=True)
