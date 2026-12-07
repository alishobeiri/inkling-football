"""Replay an observed late turn when the same runner was already visible three ticks earlier."""
from math import dist

from evaluate_inkling import simulator_slot
from football_loop import football,state
from mark_or_press import read
from match_store import load_match,save
from phase_controls import keys_for,native_controls,options
from tactical_context import direction,xy
from test_mark_or_press import OUT
from test_restart_flight import SCENARIO


if __name__=="__main__":
    seed,first,end=13117,1372,1379
    g=load_match(OUT/"development/astra"/f"match-{seed}.json")
    rows,fs=g["decisions"],g["features"]
    names,ids,_=native_controls(*options(fs))
    keys=keys_for(*options(fs))
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
        try:
            obs=env.reset()[0]
            for r in rows[:first]:
                obs=env.step(ids[r["action"]])[0][0]
            initial=state(obs,12,fs)
            assert initial==rows[first]["state"]
            start=read(initial)
            assert start and start["runner"]==9 and rows[first]["reply"]!=start["mark"]
            snap=env.get_state()
            a,b=initial["active"],start["runner"]
            def gap(s):
                return round(dist(xy(s["ours"][a]),xy(s["theirs"][b]))*54.4,2)
            result={}
            for mode in ("original","early_turn","release_sprint_then_turn"):
                env.set_state(snap)
                s=initial
                inputs=[]
                for t in range(first,end):
                    if mode=="original":
                        assert s==rows[t]["state"]
                        key=rows[t]["reply"]
                    else:
                        if s["active"]!=a or s["mode"]!="normal" or s["possession"]!=initial["possession"]:
                            break
                        x,y=xy(s["theirs"][b])
                        vx,vy=xy(s["theirs_direction"][b])
                        spot=x+3*vx-.026,y+3*vy
                        me=xy(s["ours"][a])
                        turn="x" if dist(spot,me)*54.4<.75 else direction(spot,me)
                        key="R" if mode=="release_sprint_then_turn" and t==first else turn
                    inputs.append(key)
                    s=state(env.step(ids[keys[key]])[0][0],12,fs)
                if mode=="original":
                    assert s==rows[end]["state"]
                result[mode]=dict(inputs=inputs,ticks=len(inputs),initial_gap=gap(initial),final_gap=gap(s),
                     goalward_progress=round((initial["ours"][a][0]-s["ours"][a][0])*54.4,2),
                     runner_goalward_progress=round((initial["theirs"][b][0]-s["theirs"][b][0])*54.4,2),
                     score=s["score"],possession=s["possession"])
        finally:
            env.close()
    save(OUT/"early-turn-replay.json",dict(seed=seed,start=first,end=end,controlled=a,runner=b,
         method="Diagnostic forced buttons from an identical native snapshot for 0.7 seconds.",outcomes=result))
    print(result,flush=True)
