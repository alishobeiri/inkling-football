"""From identical late-match positions, try every native button and play until the final whistle."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from demonstration_context import measurements
from demonstration_scout import scores,weights
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from live_field_context import describe
from match_field_context import describe as match_description
from match_store import save
from player_context import ACTION_KEYS

RUN=ROOT/"runs/tinker-imitation/all-button-rank"
BASE=ROOT/"runs/tinker-imitation/scout-corrected"


def collect(seed, folder=RUN):
    path=folder/f"seed-{seed}.json"
    if path.exists():
        return
    cfg=json.loads((BASE/"features.json").read_text())
    scout=cfg["demonstration_scout"]
    params=weights(scout["path"],scout["sha256"])
    rows=[];hist=[];last=-1000;phases=set()
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            obs=env.reset()[0]
            for tick in range(3001):
                s=state(obs,12,cfg)
                f=measurements(s,hist)
                base=int(scores(f,params).argmax())
                phase="attack" if f["@ owns ball"] else "defend" if f["opponent owns ball"] else "loose"
                left=s["steps_left"]
                if (65<=left<=390 and s["mode"]=="normal" and tick-last>=35
                        and len(rows)<4 and (abs(s["ball"][0])>.45 or left<130)
                        and (phase not in phases or tick-last>=85)):
                    snap=env.get_state()
                    final={}
                    for first,key in enumerate(ACTION_KEYS):
                        env.set_state(snap)
                        h=hist.copy();cur=s;button=first
                        while True:
                            h=(h+[dict(state=dict(score=cur["score"]),reply=ACTION_KEYS[button])])[-4:]
                            ob,_,done,_=env.step(button)
                            if done:
                                final[key]=list(map(int,ob[0]["score"]))
                                break
                            cur=state(ob[0],12,cfg)
                            button=int(scores(measurements(cur,h),params).argmax())
                    env.set_state(snap)
                    rows.append(dict(seed=seed,frame=tick,current_score=s["score"],text=describe(f),match_text=match_description(s,f),
                                     baseline=ACTION_KEYS[base],phase=phase,final_scores=final))
                    last=tick;phases.add(phase)
                hist=(hist+[dict(state=dict(score=s["score"]),reply=ACTION_KEYS[base])])[-4:]
                ob,_,done,_=env.step(base);obs=ob[0]
                assert done==(tick==3000)
            final_score=list(map(int,obs["score"]))
            assert all(r["final_scores"][r["baseline"]]==final_score for r in rows)
        finally:
            env.close()
    save(path,rows)
    print(seed,len(rows),sum(len(set(a-b for a,b in r["final_scores"].values()))>1 for r in rows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=RUN)
    parser.add_argument("--first-seed",type=int,default=3501)
    parser.add_argument("--train-games",type=int,default=24)
    parser.add_argument("--validation-games",type=int,default=12)
    args=parser.parse_args()
    if min(args.train_games,args.validation_games)<1:
        parser.error("Both sets need at least one game")
    folder=args.output.resolve()
    folder.mkdir(exist_ok=True)
    train=list(range(args.first_seed,args.first_seed+args.train_games))
    validation=list(range(train[-1]+1,train[-1]+1+args.validation_games))
    design=dict(training=train,validation=validation,actions=list(ACTION_KEYS),
         utility="final goals scored minus final goals conceded",
         continuation="frozen local demonstration scout from scout-corrected; identical policy for all branches",
         selection="up to four open-play positions with 65 to 390 native ticks left; score and outcomes unobserved for selection",
         prompt="live field only; no candidate order or scout estimate")
    if (folder/"design.json").exists() and json.loads((folder/"design.json").read_text())!=design:
        raise ValueError("The existing replay split differs from this design")
    save(folder/"design.json",design)
    # Interleave the splits so independent evaluation data is available early.
    jobs=[]
    for i,seed in enumerate(validation):
        jobs.extend(train[i*len(train)//len(validation):(i+1)*len(train)//len(validation)])
        jobs.append(seed)
    with ProcessPoolExecutor(max_workers=5) as pool:
        list(pool.map(collect,jobs,repeat(folder)))
