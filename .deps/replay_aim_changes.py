"""Fork known offside passes at the first actual steering choice that can be reconsidered."""
from collections import Counter
from functools import lru_cache
import json,sqlite3,sys
from pathlib import Path
from branch_return_run import collect
from compare_onside_aim import OUT
from probe_contested_outlet import BASE
from compare_dribble_pursuit import ROOT,CACHE
from evaluate_inkling import DecisionCache,simulator_slot
from match_store import load_match,save
from pass_aim_change import SYSTEM,reconsider
from pass_review import decide
from phase_controls import native_controls,options,keys_for
from sampling_protocol import policy_id

def cases(path, group=""):
    g=load_match(path);rows=g["decisions"]
    if group.startswith("all-"):
        from pass_review import followup
        starts={};next_tick=0
        for i,r in enumerate(rows):
            if i<next_tick or not reconsider(rows,i,r["reply"]) or followup(g,i):continue
            starts[i]=None
            # One independent decision per queued kick.
            next_tick=i+16
        return g,starts
    events=json.loads((BASE/"confirmation/remaining-offsides.json").read_text())["records"]
    starts={}
    for e in events:
        if e["seed"]!=g["seed"] or e["level"]!=path.parents[1].name or e["category"]!="outfield pass":continue
        for i in range(e["earliest_button"]+1,e["release"]+1):
            if reconsider(rows,i,rows[i]["reply"]):
                starts[i]=e["whistle"];break
    return g,starts

def replay(path,group):
    from football_loop import football,state
    g,starts=cases(path,group);rows=g["decisions"];fs=g["features"];records=[]
    dest=OUT/group/path.name.replace("match-","seed-")
    if not starts:
        save(dest,dict(records=[]));return
    setting=json.loads((path.parent/"settings.json").read_text())
    checkpoint=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=4096)
    def choose(system,obs):
        r=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(checkpoint,system),obs)).fetchone()
        if r:return json.loads(r[0])["key"]
        print(json.dumps([system,obs]),flush=True)
        return json.loads(input())
    def ask(pair):return choose(pair[0]["content"],pair[-1]["content"])
    action_set,ids,_=native_controls(*options(fs));keys=keys_for(*options(fs))
    with simulator_slot():
        seed=g["seed"]
        env=football.create_environment(env_name=setting["scenario"],representation="raw",other_config_options=dict(
              action_set=action_set,game_engine_random_seed=seed,episode_number=seed%2,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0];native=env.unwrapped._env._env
            for i,r in enumerate(rows):
                if i in starts:
                    start=r["state"];n=start["active"];snap=env.get_state()
                    assert state(raw,12,fs)==start
                    outcomes={}
                    for m in ("usual","guard"):
                        env.set_state(snap);z=start;h=rows[:i].copy();controls=[]
                        cfg=dict(fs,pass_aim_change=dict(system=SYSTEM,mode="guard"))
                        result="window_ended"
                        for j in range(i,min(i+70,len(rows))):
                            if m=="usual":key=rows[j]["reply"]
                            else:
                                h.append(dict(frame=j,state=z))
                                key=decide(dict(g,decisions=h,features=cfg),j,ask)
                                h[-1].update(reply=key,action=keys[key])
                            controls.append(key)
                            before=env.get_state()
                            action=ids[keys[key]];z=state(env.step(action)[0][0],12,fs)
                            if m=="usual":assert z==(rows[j+1]["state"] if j+1<len(rows) else g["final_state"])
                            if z["mode"]!="normal":
                                result=z["mode"]
                                if result=="free_kick":
                                    end_snapshot=env.get_state()
                                    try:
                                        env.set_state(before);native.config.offsides=False
                                        without=env.step(action)[0][0]
                                        if int(without["game_mode"])==0:result="offside"
                                    finally:
                                        native.config.offsides=True;env.set_state(end_snapshot)
                                break
                            if z["score"]!=start["score"]:result="goal";break
                            if z["possession"][0]==1:result="opponent";break
                            if z["possession"][0]==0 and z["possession"][1]!=n:result="teammate";break
                        if m=="usual" and starts[i] is not None:assert result=="offside" and j==starts[i],(path,i,j,starts[i],result)
                        outcomes[m]=dict(result=result,steps=j+1-i,buttons="".join(controls),x_m=round(z["ball"][0]*54.4,1),
                                         goals_for=z["score"][0]-start["score"][0],goals_against=z["score"][1]-start["score"][1])
                    records.append(dict(seed=seed,level=path.parents[1].name,tick=i,whistle=starts[i],outcomes=outcomes))
                    env.set_state(snap)
                raw=env.step(ids[r["action"]])[0][0]
            assert state(raw,12,fs)==g["final_state"]
        finally:env.close();db.close()
    save(dest,dict(records=records))

def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    cp=BASE/"confirmation/medium/guard/sampler-checkpoint.txt"
    cache=DecisionCache(CACHE,"",cp.read_text().strip())
    try:
        records=[]
        for level in ("medium","hard"):
            paths=sorted((BASE/"confirmation"/level/"guard").glob("match-*.json"))
            records.extend(collect(paths,"archived-replays-"+level,cache,OUT,__file__))
        counts={m:Counter(r["outcomes"][m]["result"] for r in records) for m in ("usual","guard")}
        save(OUT/"archived-whistle-replays.json",dict(method="Selected only original referee-confirmed offsides where the new prompt could have appeared. Fork just before the first eligible actual change in aim. Stop after a teammate or opponent controls, the first whistle, a goal, or 70 ticks. Confirm offside by rerunning the same native tick with offsides disabled.",counts=counts,records=records))
        print(counts,flush=True)
    finally:cache.db.close()
if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:replay(Path(sys.argv[2]),sys.argv[3])
    else:main()
