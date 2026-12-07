"""Replay observed hazardous flights from identical positions with the hosted player."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import sqlite3
import sys

from audit_backward_flights import OUT,ROOT,flights
from backward_loft import SYSTEM
from branch_return_run import collect
from diagnose_frozen_difficulty import CACHE
from evaluate_inkling import DecisionCache,simulator_slot
from match_store import load_match,save
from phase_controls import options,native_controls,keys_for
from player_context import messages_at
from sampling_protocol import policy_id

SOURCE=OUT.parent/"return-first-touch/confirmation"
DEST=OUT/"same-position"
WINDOW=120


def opening(rows,event):
    tick,n=event["first_frame"],event["passer"]
    earliest=tick
    for t in range(tick-1,max(-1,tick-24),-1):
        s=rows[t]["state"]
        if (s["mode"]!="normal" or s["active"]!=n or s["possession"][0]==1 or s["score"]!=rows[tick]["state"]["score"]
                or s["possession"][0]==0 and s["possession"][1]!=n):break
        if s["possession"]==[0,n] and rows[t]["reply"] in ("l","h","p","s"):earliest=t
    return earliest


def engine(path,group):
    from football_loop import football,state
    g=load_match(path)
    rows,fs,seed=g["decisions"],g["features"],g["seed"]
    settings=json.loads((path.parent/"settings.json").read_text())
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    goals={opening(rows,e):e for e in flights(g) if e["start_x"]<0}
    if group=="corner":goals={t:e for t,e in goals.items() if e["frame"]==111}
    name,ids,_=native_controls(*options(fs))
    keys=keys_for(*options(fs))
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=4096)
    def choose(system,observation):
        result=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),observation)).fetchone()
        if result:return json.loads(result[0])["key"]
        print(json.dumps([system,observation]),flush=True)
        return json.loads(input())
    results=[]
    with simulator_slot():
        env=football.create_environment(env_name=settings["scenario"],representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set=name,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for i,r in enumerate(rows):
                if i in goals:
                    origin=r["state"]
                    assert state(raw,12,fs)==origin
                    snap=env.get_state()
                    variants={}
                    for mode in ("usual","ground","ground_aim"):
                        env.set_state(snap)
                        z=origin
                        history=rows[:i].copy()
                        features=fs if mode=="usual" else dict(fs,backward_loft=dict(mode=mode,system=SYSTEM))
                        first=None
                        first_other=None
                        restart=None
                        for age in range(min(WINDOW,len(rows)-i)):
                            t=i+age
                            history.append(dict(frame=t,state=z))
                            if mode=="usual":key=rows[t]["reply"]
                            else:
                                a,b=messages_at(dict(g,features=features,decisions=history),len(history)-1)
                                key=choose(a["content"],b["content"])
                            if first is None and key!=rows[t]["reply"]:
                                assert z==rows[t]["state"]
                                first=dict(tick=t,before=rows[t]["reply"],after=key)
                            history[-1].update(reply=key,action=keys[key])
                            batch,_,done,_=env.step(ids[keys[key]])
                            z=state(batch[0],12,fs)
                            if mode=="usual":
                                assert z==(rows[t+1]["state"] if t+1<len(rows) else g["final_state"])
                            if z["score"]!=origin["score"] or done:break
                            if restart is None and z["mode"]!="normal":restart=z["mode"]
                            if first_other is None and z["possession"][0]>=0 and z["possession"]!=origin["possession"]:
                                first_other=z["possession"]
                        local=dict(g,decisions=history[i:],final_state=z)
                        flights_out=list(flights(local))
                        variants[mode]=dict(first_change=first,gf=z["score"][0]-origin["score"][0],ga=z["score"][1]-origin["score"][1],
                                            backward_airborne=sum(e["start_x"]<0 for e in flights_out),first_other=first_other,restart=restart)
                    results.append(dict(seed=seed,tick=i,observed=goals[i],outcomes=variants))
                    env.set_state(snap)
                raw=env.step(ids[r["action"]])[0][0]
            assert state(raw,12,fs)==g["final_state"]
        finally:
            env.close()
            db.close()
    save(DEST/group/path.name.replace("match-","seed-"),dict(seed=seed,records=results))


def run():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    DEST.mkdir(exist_ok=True)
    checkpoint=(SOURCE/"hard/usual/sampler-checkpoint.txt").read_text().strip()
    cache=DecisionCache(CACHE,"",checkpoint)
    try:
        for level,policy in (("hard","usual"),("medium","usual"),("corner","move")):
            folder=SOURCE/("hard" if level=="corner" else level)/policy
            if level=="corner":paths=[folder/"match-15689.json"]
            else:
                cases=json.loads((OUT/f"archive-{level}.json").read_text())["cases"]
                paths=[folder/f"match-{n}.json" for n in sorted({e["seed"] for e in cases if e["start_x"]<0})]
            assert (folder/"sampler-checkpoint.txt").read_text().strip()==checkpoint
            records=collect(paths,level,cache,DEST,__file__)
            totals={}
            for m in ("usual","ground","ground_aim"):
                tota=Counter()
                for r in records:
                    o=r["outcomes"][m]
                    tota.update(cases=1,changed=o["first_change"] is not None,gf=o["gf"],ga=o["ga"],backward_airborne=o["backward_airborne"])
                totals[m]=tota
            save(DEST/(level+".json"),dict(summary=totals,records=records))
            print(level,totals,flush=True)
    finally:cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    else:run()
