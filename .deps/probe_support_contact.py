"""Repeat actual named short passes from the instant after the button press."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import sqlite3
import sys

from branch_return_run import collect
from compare_dribble_pursuit import ROOT,CACHE
from compare_onside_support import OUT as SOURCE
from evaluate_inkling import DecisionCache,simulator_slot
from match_store import load_match,save
from phase_controls import options,native_controls,keys_for
from player_context import messages_at
from sampling_protocol import policy_id
from support_followthrough import SYSTEM,named_pass,messages as hold_messages

OUT=SOURCE/"through-contact"

def engine(path,group):
    from football_loop import football,state
    g=load_match(path);rows,fs,seed=g["decisions"],g["features"],g["seed"]
    points={i+1:n for i,r in enumerate(rows[:-45]) if r["reply"]=="p" and (n:=named_pass(g,i)) is not None}
    cfg=dict(fs,support_followthrough={"system":SYSTEM})
    name,ids,_=native_controls(*options(fs));keys=keys_for(*options(fs))
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=2048)
    def choose(system,text):
        rec=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if rec:return json.loads(rec[0])["key"]
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    events=[]
    with simulator_slot():
        env=football.create_environment(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],
                representation="raw",other_config_options=dict(action_set=name,game_engine_random_seed=seed,episode_number=seed%2,
                render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for i,r in enumerate(rows):
                if i in points:
                    before=rows[i-1]["state"];n=before["active"];who=points[i]
                    snap=env.get_state();z0=r["state"];assert state(raw,12,fs)==z0
                    outcomes={}
                    for mode in ("usual","hold"):
                        z=z0;history=rows[:i].copy();env.set_state(snap);first=None;dest=None
                        for j in range(i,i+40):
                            side,owner=z["possession"]
                            if z["score"]!=before["score"] or z["mode"]!="normal":break
                            if side==1 or side==0 and owner!=n:
                                dest=[side,owner];break
                            if mode=="usual":key=rows[j]["reply"]
                            else:
                                history.append(dict(frame=j,state=z))
                                game=dict(g,decisions=history,features=cfg)
                                pair=hold_messages(game,j)
                                if pair is None:pair=messages_at(dict(game,features=fs),j)
                                key=choose(pair[0]["content"],pair[1]["content"])
                                history[-1].update(reply=key,action=keys[key])
                            if first is None and key!=rows[j]["reply"]:
                                assert z==rows[j]["state"];first=j
                            z=state(env.step(ids[keys[key]])[0][0],12,fs)
                            if mode=="usual":assert z==rows[j+1]["state"]
                        if dest is None and z["mode"]=="normal" and z["score"]==before["score"]:
                            side,owner=z["possession"]
                            if side==1 or side==0 and owner!=n:dest=[side,owner]
                        category=("named" if dest==[0,who] else "other" if dest and dest[0]==0 else "intercepted" if dest else "unresolved")
                        outcomes[mode]=dict(outcome=category,tick=j,first_changed=first)
                    events.append(dict(seed=seed,tick=i-1,target=who,outcomes=outcomes))
                    env.set_state(snap)
                raw=env.step(ids[r["action"]])[0][0]
            assert state(raw,12,fs)==g["final_state"]
        finally:
            env.close();db.close()
    save(OUT/group/path.name.replace("match-","seed-"),dict(records=events))

def run():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    seeds=list(range(15925,15935))
    save(OUT/"design.json",dict(seeds=seeds,method="Every named support pass on the first ten hard and ten medium fixtures, starting immediately after Inkling presses p. Compare the first actual teammate or opponent to control the ball within four seconds. All subsequent choices sampled by the frozen player."))
    p=SOURCE/"development/hard/guard"
    cache=DecisionCache(CACHE,"",(p/"sampler-checkpoint.txt").read_text().strip())
    try:
        for level in ("hard","medium"):
            files=[SOURCE/f"development/{level}/guard/match-{s}.json" for s in seeds]
            for f in files:
                while not f.exists():
                    import time
                    time.sleep(2)
            rs=collect(files,level,cache,OUT,__file__)
            totals={m:Counter(r["outcomes"][m]["outcome"] for r in rs) for m in ("usual","hold")}
            print(level,totals,flush=True)
            save(OUT/f"{level}.json",dict(matches=len(files),changed=sum(r["outcomes"]["hold"]["first_changed"] is not None for r in rs),totals=totals,records=rs))
    finally:cache.db.close()

if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    else:run()
