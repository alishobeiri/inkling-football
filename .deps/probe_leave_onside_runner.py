"""Replay Inkling leaving a pass for an onside teammate, validating the whistle and which side collected it."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json,sqlite3,sys
from branch_return_run import collect
from check_leave_onside_runner import OUT
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache,simulator_slot
from leave_onside_runner import SYSTEM,opportunity
from match_store import load_match,save
from pass_review import decide
from phase_controls import native_controls,options,keys_for
from probe_contested_outlet import OFFICIAL
from sampling_protocol import policy_id

def archive(stage):
    return json.loads((OUT/(stage+"-opportunities.json")).read_text())["records"]
def replay(path,group):
    from football_loop import football,state
    release_test=group.startswith("release-")
    if release_test:
        from probe_kick_release_aim import source, OUT as destination
        from kick_release_aim import decide as decide_release, SYSTEM as release_system
        split=group.split("-")[1]
        positions={r["tick"]:r for r in source(split) if Path(r["path"])==path}
    else:
        destination=OUT
        split=group.split("-")[0];positions={r["tick"]:r for r in archive(split) if Path(r["path"])==path}
    g=load_match(path);rows=g["decisions"];fs=g["features"];seed=g["seed"]
    cfg={**fs,"leave_onside_runner":dict(system=SYSTEM,mode="leave")}
    if release_test:
        cfg={**fs,"kick_release_aim":dict(system=release_system,rule=next(iter(positions.values()))["rule"])}
    names,ids,_=native_controls(*options(fs));keys=keys_for(*options(fs))
    scenario=json.loads((path.parent/"settings.json").read_text())["scenario"]
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=4096)
    def ask(system,text):
        res=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if res:return json.loads(res[0])["key"]
        print(json.dumps([system,text]),flush=True);return json.loads(input())
    def sample(pair):return ask(pair[0]["content"],pair[1]["content"])
    results=[]
    with simulator_slot():
        env=football.create_environment(env_name=scenario,representation="raw",other_config_options=dict(action_set=names,
              game_engine_random_seed=seed,episode_number=seed%2,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0];native=env.unwrapped._env._env;assert native.config.offsides
            for i,row in enumerate(rows):
                if i in positions:
                    event=positions[i];s=row["state"];snap=env.get_state();assert state(raw,12,fs)==s
                    outcomes={}
                    for mode in ("usual","aim" if release_test else "leave"):
                        env.set_state(snap);z=s;hist=rows[:i].copy();first=None;step_aside=0;count=0;first_key=None;phase=True;ours=0
                        for j in range(i,min(len(rows),i+100)):
                            if mode=="usual":k=rows[j]["reply"]
                            else:
                                hist.append(dict(frame=j,state=z))
                                if release_test:
                                    same=j==i
                                    play=decide_release if same else decide
                                    alternative=event["other"]
                                else:
                                    hit=opportunity(hist,j) if first is None else None
                                    same=hit is not None and hit[0]==event["release"]
                                    play=decide
                                    alternative=hit[3] if same else None
                                k=play(dict(g,decisions=hist,features=cfg if same else fs),j,sample)
                                if release_test and same:
                                    assert hist[-1]["release_reply"]==rows[j]["reply"]==event["proposed"]
                                hist[-1].update(reply=k,action=keys[k])
                                if same:count+=1;step_aside+=k==alternative
                            if j==i:first_key=k
                            before=env.get_state() if first is None else None
                            action=ids[keys[k]];after=state(env.step(action)[0][0],12,fs)
                            if mode=="usual":assert after==(rows[j+1]["state"] if j+1<len(rows) else g["final_state"])
                            stopped=after["mode"]!="normal" or after["score"]!=s["score"]
                            team,num=after["possession"]
                            if first is None:
                                if after["mode"]=="free_kick":
                                    env.set_state(before);native.config.offsides=False
                                    try:off=int(env.step(action)[0][0]["game_mode"])==0
                                    finally:native.config.offsides=True;env.set_state(before)
                                    assert state(env.step(action)[0][0],12,fs)==after
                                    first="offside" if off else "other stoppage"
                                elif stopped:first="other stoppage"
                                elif team>=0 and (not release_test or team==1 or num!=s["active"]):
                                    first="their possession" if team==1 else "onside teammate" if num==event["support"] else "our other touch"
                            if stopped or team==1:phase=False
                            if phase and team==0 and (not release_test or first is not None):ours+=1
                            z=after
                            if z["score"]!=s["score"]:break
                        outcomes[mode]=dict(first=first or "no first touch",first_key=first_key,ours=ours,offered=count,stepped=step_aside,
                              gf=z["score"][0]-s["score"][0],ga=z["score"][1]-s["score"][1])
                    if not release_test:assert outcomes["usual"]["first"]==event["outcome"] or event["outcome"]=="no first touch"
                    results.append(dict(event=event,outcomes=outcomes));env.set_state(snap)
                raw=env.step(ids[row["action"]])[0][0]
            assert state(raw,12,fs)==g["final_state"]
        finally:env.close();db.close()
    save(destination/group/path.name.replace("match-","seed-"),dict(records=results))
def run():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    criteria=dict(method="At the first eligible observable tick of each loose pass offer the controlled runner a step away or continuing their heading. Keep this context only for the original release. Replay both arms to ten seconds or a goal, identify an offside by replaying the first free kick with the referee rule disabled, and check whether we actually get the ball. Require a reduction in offsides plus more teammate receptions or more initial possession ticks in each split, and no worse goals for or against.")
    save(OUT/"trial-design.json",criteria)
    cache=DecisionCache(CACHE,"",(OFFICIAL/"sampler-checkpoint.txt").read_text().strip());results={}
    try:
        for split in ("development","reserve"):
            events=archive(split);records=[]
            for l in ("medium","hard"):
                paths=sorted({Path(r["path"]) for r in events if r["level"]==l})
                records.extend(collect(paths,split+"-"+l,cache,OUT,__file__))
            totals={}
            for mode in ("usual","leave"):
                c=Counter(positions=len(records))
                for r in records:
                    o=r["outcomes"][mode]
                    c.update(offsides=o["first"]=="offside",our_first=o["first"] in ("onside teammate","our other touch"),named=o["first"]=="onside teammate",
                        their_first=o["first"]=="their possession",controlled_ticks=o["ours"],steered=o["stepped"],cues=o["offered"],gf=o["gf"],ga=o["ga"])
                totals[mode]=c
            a,b=totals["leave"],totals["usual"]
            passed=a["offsides"]<b["offsides"] and (a["our_first"]>b["our_first"] or a["controlled_ticks"]>b["controlled_ticks"]) and a["gf"]>=b["gf"] and a["ga"]<=b["ga"]
            results[split]=dict(totals=totals,passed=passed);print(split,totals,passed,flush=True)
        save(OUT/"branch-results.json",dict(results=results,passed=all(v["passed"] for v in results.values())))
    finally:cache.db.close()
if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:replay(Path(sys.argv[2]),sys.argv[3])
    else:run()
