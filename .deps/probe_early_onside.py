"""Compare Inkling's early pass and normal play from the same state with active offside calls."""
from collections import Counter
from functools import lru_cache
from math import dist
from pathlib import Path
import json, sqlite3, sys
from scan_early_onside import OUT
from compare_dribble_pursuit import ROOT,CACHE
from branch_return_run import collect
from evaluate_inkling import DecisionCache,simulator_slot
from match_store import load_match,save
from phase_controls import options,native_controls,keys_for
from player_context import messages_at
from early_onside import SYSTEM,messages
from passing_targets import held_key
from sampling_protocol import policy_id
from tactical_context import xy

def engine(path,level):
    from football_loop import football,state
    g=load_match(path);rows,fs,seed=g["decisions"],g["features"],g["seed"]
    points={p["i"]:p for d in json.loads((OUT/"openings.json").read_text()) if d["path"]==str(path) for p in d["points"]}
    cfg=dict(fs,early_onside={"system":SYSTEM})
    name,ids,_=native_controls(*options(fs));keys=keys_for(*options(fs))
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=2048)
    def choose(system,text):
        record=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if record:return json.loads(record[0])["key"]
        print(json.dumps([system,text]),flush=True);return json.loads(input())
    data=[]
    with simulator_slot():
        env=football.create_environment(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],representation="raw",
            other_config_options=dict(action_set=name,game_engine_random_seed=seed,episode_number=seed%2,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0];native=env.unwrapped._env._env
            for i,r in enumerate(rows):
                if i in points:
                    before=r["state"];savepoint=env.get_state();assert before==state(raw,12,fs)
                    outcomes={}
                    for mode in ("usual","early","through_contact"):
                        env.set_state(savepoint);hist=rows[:i].copy();z=before;first=None;ownbox=False;whistle=False
                        restart=None;ended=False;entry=None;aim=held_key(before);holding=False
                        for j in range(i,i+100):
                            k=rows[j]["reply"] if mode=="usual" else None
                            if k is None:
                                hist.append(dict(frame=j,state=z));args=dict(g,decisions=hist)
                                pair=messages_at(args,j)
                                if j==i:
                                    pair=messages(dict(args,features=cfg),j)
                                elif holding:
                                    if (j-i>15 or z["mode"]!="normal" or z["active"]!=before["active"] or
                                            z["possession"]!=before["possession"]):holding=False
                                    else:
                                        pair=[dict(role="system",content=SYSTEM),dict(role="user",content=
                                            f"The ground pass is queued. {aim}=keep it aimed along the run | 5=leave the current controls")]
                                k=choose(pair[0]["content"],pair[1]["content"])
                                hist[-1].update(reply=k,action=keys[k])
                            if j==i:entry=k;holding=(mode=="through_contact" and k=="p")
                            # Only fork for adjudication when an open-play transition actually produces a free kick.
                            snap=env.get_state() if z["mode"]=="normal" and not ended else None
                            z=state(env.step(ids[keys[k]])[0][0],12,fs)
                            if mode=="usual":assert z==rows[j+1]["state"]
                            if not ended and z["mode"]!="normal":
                                restart=z["mode"];ended=True
                                if restart=="free_kick" and snap is not None:
                                    env.set_state(snap);native.config.offsides=False
                                    try:alt=env.step(ids[keys[k]])[0][0]
                                    finally:native.config.offsides=True;env.set_state(snap)
                                    replay=state(env.step(ids[keys[k]])[0][0],12,fs)
                                    assert replay==z
                                    if int(alt["game_mode"])==0:
                                        ball=xy(z["ball"])
                                        distances=[min(dist(xy(p),ball) for p,on in zip(z[t],z[t+"_active"]) if on) for t in ("ours","theirs")]
                                        whistle=distances[1]<distances[0]
                            if z["score"]!=before["score"]:break
                            team,owner=z["possession"]
                            if not ended and team==0 and z["ball"][0]>.697 and abs(z["ball"][1])<.24:ownbox=True
                            if not ended and first is None and (team==1 or team==0 and owner!=before["active"]):first=[team,owner]
                            if team==1:ended=True
                        outcomes[mode]=dict(chosen=entry,target_received=first==[0,points[i]["runner"]],received=first is not None and first[0]==0,
                            offside=whistle,box=ownbox,gf=z["score"][0]-before["score"][0],ga=z["score"][1]-before["score"][1])
                    data.append(dict(**points[i],seed=seed,outcomes=outcomes));env.set_state(savepoint)
                raw=env.step(ids[r["action"]])[0][0]
            assert state(raw,12,fs)==g["final_state"]
        finally:env.close();db.close()
    save(OUT/level/path.name.replace("match-","seed-"),dict(records=data))

def run():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    points=json.loads((OUT/"openings.json").read_text());files=[Path(g["path"]) for g in points if g["points"]]
    cp=(files[0].parent/"sampler-checkpoint.txt").read_text().strip()
    save(OUT/"branch-design.json",dict(method="Compare actual play, an early-pass option once, and the same option with the model choosing its wind-up direction. Verify observed native states. Measure the first receiver, confirmed attacking offside and attacking box entry in the same possession and goals within 100 ticks. Require extra receptions by the named onside runner, with no increase in offsides or goals against and no reduction of goals for across positions before full matched trials."))
    cache=DecisionCache(CACHE,"",cp)
    try:
        totals={}
        for level in ("medium","hard"):
            data=collect([p for p in files if p.parents[1].name==level],level,cache,OUT,__file__)
            totals[level]={m:dict(Counter({k:sum(r["outcomes"][m][k] for r in data) for k in ("target_received","received","offside","box","gf","ga")}),
                                 positions=len(data),short_pass=sum(r["outcomes"][m]["chosen"]=="p" for r in data)) for m in ("usual","early","through_contact")}
            print(level,totals[level],flush=True)
        save(OUT/"branch-results.json",totals)
    finally:cache.db.close()
if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    else:run()
