"""Screen touchline symmetry of the action context, then confirm a frozen candidate on new games."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from demonstration_context import measurements
from demonstration_scout import messages as original_messages
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_analysis import score_totals
from match_store import load_match,save
from mirrored_scout import REFLECT,reflection,messages
from player_context import ACTION_KEYS,KEY_TO_ACTION
from sampling_protocol import policy_id

RUN=ROOT/"runs/tinker-imitation"
PAIR=RUN/"goal-tuned-pair-distillation"
BASE=RUN/"scout-corrected-goal-search"
OUT=PAIR/"mirror-context"
CHOICES={"original":("none",0),"defense":("defense",.5),"possession":("possession",.5),
         "half":("all",.5),"quarter":("all",.25)}
SPATIAL={"original":("none",0),"defense":("defense",1.),"full":("all",1.),"half":("all",.5),"quarter":("all",.25)}


def validate_input():
    # Recompute the measurements after reflecting every player and the ball, including sticky direction.
    game=load_match(BASE/"match-42.json")
    buttons={KEY_TO_ACTION[k]:KEY_TO_ACTION[v] for k,v in REFLECT.items()}
    for i in range(0,3001,19):
        s=game["decisions"][i]["state"]; h=game["decisions"][max(0,i-4):i]
        flipped=dict(s,sticky=[buttons.get(k,k) for k in s["sticky"]])
        for k in ("ball","ball_direction"):
            flipped[k]=s[k].copy();flipped[k][1]*=-1
        for k in ("ours","theirs","ours_direction","theirs_direction"):
            flipped[k]=[[x,-y] for x,y in s[k]]
        f=measurements(s,h);other=measurements(flipped,h)
        take,sign=reflection(tuple(f))
        assert np.allclose(np.array(list(f.values()))[take]*sign,list(other.values()))


def play(job):
    seed,variant,spatial=job
    folder=RUN/"spatial-scout" if spatial else OUT
    path=folder/variant/f"seed-{seed}.json"
    if path.exists():
        return json.loads(path.read_text())["score"]
    ranked=json.loads((PAIR/"phase-context-search/ranked-responses.json").read_text())
    checkpoint=(PAIR/"sampler-checkpoint.txt").read_text().strip()
    assert ranked["policy"]==policy_id(checkpoint,ranked["system"])
    cfg=json.loads((BASE/"features.json").read_text())
    scope,weight=(SPATIAL if spatial else CHOICES)[variant]
    if spatial:
        from spatial_scout import messages as spatial_messages
        cfg["spatial_scout"]=dict(**json.loads((folder/"model.json").read_text()),scope=scope,weight=weight)
    else:
        cfg["mirrored_scout"]=dict(scope=scope,weight=weight)
    game=dict(view=12,features=cfg,system_prompt=ranked["system"])
    h=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            obs=env.reset()[0]
            for i in range(3001):
                s=state(obs,12,cfg)
                game["decisions"]=h+[dict(state=s)]
                if spatial:
                    reply=spatial_messages(game,len(h)) if weight else None
                    reply=reply or original_messages(game,len(h))
                else:
                    reply=messages(game,len(h))
                if scope=="none" and i%109==0:
                    assert reply==original_messages(game,len(h))
                k=ranked["keys"][reply[-1]["content"]]
                h=(h+[dict(state=dict(score=s["score"]),reply=k)])[-4:]
                new,_,done,_=env.step(ACTION_KEYS.index(k));obs=new[0]
                assert done==(i==3000)
        finally:env.close()
    score=list(map(int,obs["score"]))
    save(path,dict(seed=seed,policy=ranked["policy"],frames=3001,score=score))
    return score


def quality(q):
    return q["clean_wins"],-q["goals_against"],q["wins"],q["goals_for"]


if __name__=="__main__":
    options=argparse.ArgumentParser()
    options.add_argument("--spatial",action="store_true",help="Evaluate attention over every player with the same real hosted responses")
    spatial=options.parse_args().spatial
    validate_input()
    root=RUN/"spatial-scout" if spatial else OUT
    variants=SPATIAL if spatial else CHOICES
    first_seed=6201 if spatial else 5801
    screen=list(range(first_seed,first_seed+20));confirm=list(range(first_seed+20,first_seed+60))
    root.mkdir(exist_ok=True)
    save(root/("match-design.json" if spatial else "design.json"),dict(screen=screen,confirmation=confirm,choices=variants,
         comparison=("Rank with a learned representation of all 22 players." if spatial else "Average directional estimates from both touchlines.")+
         " Inkling chooses every native key. Confirm the best alternative from 20 games on 40 distinct medium games."))
    choices=list(variants)
    for k in choices:(root/k).mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name,seeds in (("screen",screen),("confirmation",confirm)):
            jobs=[(s,v,spatial) for s in seeds for v in choices]
            games=list(pool.map(play,jobs))
            stats={v:score_totals([sc for (_,k,_),sc in zip(jobs,games) if k==v]) for v in choices}
            save(root/f"{name}.json",stats);print(name,stats,flush=True)
            if name=="screen":
                chosen=max(choices[1:],key=lambda k:quality(stats[k]))
                choices=["original",chosen]
    if quality(stats[chosen])>quality(stats["original"]):
        folder=root/"frozen";folder.mkdir(exist_ok=True)
        scope,weight=variants[chosen]
        cfg=json.loads((BASE/"features.json").read_text())
        if spatial:
            cfg["spatial_scout"]=dict(**json.loads((root/"model.json").read_text()),scope=scope,weight=weight)
        else:
            cfg["mirrored_scout"]=dict(scope=scope,weight=weight)
        save(folder/"features.json",cfg)
        shutil.copyfile(BASE/"tactics.txt",folder/"tactics.txt")
        shutil.copyfile(PAIR/"sampler-checkpoint.txt",folder/"sampler-checkpoint.txt")
