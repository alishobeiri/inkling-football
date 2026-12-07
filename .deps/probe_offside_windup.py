"""Check when native direction changes can still rescue one confirmed offside pass."""
from pathlib import Path
import json
from compare_onside_guard import ROOT, OUT
from match_store import load_match, save
from phase_controls import options, native_controls, keys_for
from football_loop import football, state
from offside_guard import onside_outlet
from passing_targets import receivers

path=ROOT/"runs/hard-development/keeper-loft-target/development/hard/usual/match-15805.json"
g=load_match(path)
rows,fs=g["decisions"],g["features"]
name,ids,_=native_controls(*options(fs))
keys=keys_for(*options(fs))
env=football.create_environment(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],representation="raw",
            other_config_options={"action_set":name,"game_engine_random_seed":g["seed"],"episode_number":g["seed"]%2})
results=[]
try:
    raw=env.reset()[0]
    for i in range(33):
        s=state(raw,12,fs)
        assert s==rows[i]["state"]
        if i in (19,23,25,27,28,29,30,31,32):
            outlet=onside_outlet(s,receivers(s,rows[i-1]["state"]))
            if outlet:
                _,aim,n=outlet
                snap=env.get_state()
                for duration in (1,4):
                    ownership=[]
                    for j in range(i,44):
                        k=aim if j<i+duration else rows[j]["reply"]
                        result=env.step(ids[keys[k]])[0][0]
                        z=state(result,12,fs)
                        if z["possession"][0]>=0 and z["possession"]!=s["possession"]:
                            ownership.append(z["possession"])
                        if z["mode"]!="normal":break
                    results.append(dict(start=i,hold=duration,aim=aim,outlet=n,first_new_owner=ownership[0] if ownership else None,
                                        mode=z["mode"],end=j+1))
                    env.set_state(snap)
        raw=env.step(ids[rows[i]["action"]])[0][0]
finally:env.close()
save(OUT/"windup-timing-probe.json",results)
for r in results:print(r)
