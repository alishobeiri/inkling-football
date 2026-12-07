"""Test how consecutive native shot inputs affect ball flight and scoring from identical positions."""
from concurrent.futures import ProcessPoolExecutor
import json
from math import hypot
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate_inkling import simulator_slot, SCENARIO
from football_loop import football, INKLING, state
from match_store import load_match, save
from player_context import messages_at
from pressure_controls import PRESSURE_RULES, keys_for, native_controls
from sampling_protocol import policy_id
from shooting_window import geometry

FAMILY = ROOT/"runs/reliability/pressure-replays"
OUT = FAMILY/"shot-duration"
DURATIONS = (1,2,4,6)


def probe(seed):
    path=OUT/f"seed-{seed}.json"
    if path.exists():
        return
    game=load_match(FAMILY/"training-reference"/f"match-{seed}.json")
    cfg=game["features"]
    system=game["system_prompt"]
    single=dict(system_prompt=system,features=cfg,view=12,decisions=[{}])
    answers={}
    with sqlite3.connect(f"file:{ROOT/'runs/reliability/v03/hosted-actions.sqlite'}?mode=ro",uri=True) as db:
        for prompt in (system,system+"\n"+PRESSURE_RULES):
            answers[prompt]={t:json.loads(a)["key"] for t,a in db.execute(
                "SELECT observation,result FROM decisions WHERE policy=?",(policy_id(INKLING,prompt),))}
    name,indices,_=native_controls(True)
    controls={k:indices[a] for k,a in keys_for(True).items()}
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":name,
            "render_resolution_x":960,"render_resolution_y":540})
        def run(snap,hold,initial):
            env.set_state(snap)
            peak=height=0.
            first_flight=None
            for tick in range(48):
                if tick<6:
                    key="s" if tick<hold else "5"
                elif tick%2:
                    key="5"
                else:
                    single["decisions"][0]["state"]=state(obs,12,cfg)
                    ins,req=messages_at(single,0)
                    key=answers[ins["content"]].get(req["content"])
                    if key is None:
                        return None
                ob,_,done,_=env.step(controls[key]);obs=ob[0]
                if done:
                    raise ValueError("Unexpected terminal frame in shot probe")
                if tick<20 and int(obs["ball_owned_team"])==-1:
                    vx,vy,_=obs["ball_direction"]
                    if vx>.015:
                        if first_flight is None:
                            first_flight=tick+1
                        peak=max(peak,hypot(float(vx),1.537*float(vy)))
                        height=max(height,float(obs["ball"][2]))
                a,b=map(int,obs["score"])
                if [a,b]!=initial:
                    break
            return dict(scored=a-initial[0],conceded=b-initial[1],first_flight=first_flight,
                        peak_speed=round(peak,4),height=round(height,3))
        cases=[]
        selected=0
        try:
            obs=env.reset()[0]
            seen=-100
            for row in game["decisions"]:
                s=row["state"];frame=row["frame"];n=s["active"]
                if (row["reply"]=="s" and s["possession"]==[0,n] and n and s["mode"]=="normal" and
                        s["ball"][0]>.48 and frame-seen>=22 and s["steps_left"]>50):
                    seen=frame
                    assert state(obs,12,cfg)==s
                    snap=env.get_state()
                    shots={k:run(snap,k,s["score"]) for k in DURATIONS}
                    env.set_state(snap)
                    selected+=1
                    if all(value is not None for value in shots.values()):
                        cases.append(dict(frame=frame,features=geometry(s),shots=shots))
                for action in (controls[row["reply"]],0):
                    ob,_,done,_=env.step(action);obs=ob[0]
                    if done:break
            assert done and list(obs["score"])==game["score"]
        finally:
            env.close()
    save(path,dict(seed=seed,selected=selected,cases=cases))
    print(seed,len(cases),flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(probe,range(3101,3149)))
