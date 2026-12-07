"""Collect native next-shirt labels with and without tapping switch, from the same state."""
from concurrent.futures import ProcessPoolExecutor
import json,sys
from pathlib import Path
import numpy as np
from audit_final_receptions import OUT,ROOT
from football_loop import football,state
from phase_controls import options,native_controls
from match_store import load_match,save
from pass_defender_assignment import released,read
from loose_ball_switch import encode
DEST=OUT/"native-switch"
def one(path):
    level=path.parents[1].name;folder=DEST/level;seed=int(path.stem.split("-")[-1]);dest=folder/f"seed-{seed}.npz"
    if dest.exists():return
    g=load_match(path);rs=g["decisions"];fs=g["features"];setting=json.loads((path.parent/"settings.json").read_text())
    name,ids,_=native_controls(*options(fs));assert "switch" in ids
    forecast=json.loads((OUT/"forecast.json").read_text())
    env=football.create_environment(env_name=setting["scenario"],representation="raw",other_config_options=dict(action_set=name,
        game_engine_random_seed=seed,episode_number=seed%2,render_resolution_x=960,render_resolution_y=540))
    sample=[]
    try:
        obs=env.reset()[0]
        for i,r in enumerate(rs):
            s=r["state"];k=released(rs,i)
            if k is not None and s["active"] and r["reply"]!="w":
                assert state(obs,12,fs)==s
                info=read(rs,i,forecast)
                snap=env.get_state();sw=int(env.step(ids["switch"])[0][0]["active"]);env.set_state(snap)
                obs=env.step(ids[r["action"]])[0][0];baseline=int(obs["active"])
                assert state(obs,12,fs)==(rs[i+1]["state"] if i+1<len(rs) else g["final_state"])
                x,mask=encode(s,k);sample.append((x,mask,[sw,baseline],info["shirt"] if info and info["switch"] else -1))
            else:obs=env.step(ids[r["action"]])[0][0]
        assert state(obs,12,fs)==g["final_state"]
    finally:env.close()
    if sample:
        x,m,y,desired=(np.asarray(v) for v in zip(*sample))
        tmp=dest.with_suffix(".partial.npz");np.savez_compressed(tmp,x=x,m=m,y=y,desired=desired);tmp.replace(dest)
    else:raise ValueError(path)
if __name__=="__main__":
    DEST.mkdir(exist_ok=True)
    for l in ("medium","hard"):(DEST/l).mkdir(exist_ok=True)
    groups=json.loads((OUT/"forecast-design.json").read_text())["groups"]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for k,paths in groups.items():
            list(pool.map(one,[ROOT/p for p in paths]))
            print(k,len(paths),flush=True)
