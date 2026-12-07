"""Replay the official draw in which a missed short-pass warning preceded the equalizer."""
from functools import lru_cache
from pathlib import Path
from math import log,exp
import sqlite3,sys,json
from branch_return_run import collect
from compare_dribble_pursuit import CACHE,ROOT
from compare_leading_offsides import OUT as PARENT
from evaluate_inkling import DecisionCache,simulator_slot
from match_store import load_match,save
from offside_attempt import facts,log_odds
from pass_review import followup
from phase_controls import native_controls,keys_for,options
from protect_lead_pass import decide,policy
from sampling_protocol import policy_id
from trace_offside_contacts import trace
from audit_referee_offsides import inspect

OUT=PARENT/"offside-equalizer"
def setup():
    review=json.loads((PARENT/"official-medium-review.json").read_text())
    goals=[e for m in review["matches"] for e in m["concessions"] if e["direct_from_offside"]]
    assert len(goals)==1
    return Path(goals[0]["file"]),goals[0]["tick"]

def engine(path):
    from football_loop import football,state
    g=load_match(path);rows=g["decisions"];fs=g["features"];seed=g["seed"]
    _,goal=setup();refs=inspect(path)["offsides"]
    wh=max(e["decision"] for e in refs if e["awarded_to"]==1 and e["decision"]<goal)
    detail=trace(g,wh);i=detail["earliest_button"];row=rows[i];assert row["reply"]==row["proposed_reply"]=="p"
    val=log_odds(facts(rows,i,"p"),fs["pass_review"]["model"])
    cut=fs["protect_lead_pass"]["short_cut"];assert log(.09/.91)<=val<cut
    cfg=dict(fs,protect_lead_pass=dict(fs["protect_lead_pass"],short_cut=log(.09/.91)))
    names,ids,_=native_controls(*options(fs));keys=keys_for(*options(fs))
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    @lru_cache(maxsize=4096)
    def ask(a,b):
        row=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,a),b)).fetchone()
        if row:return json.loads(row[0])["key"]
        print(json.dumps([a,b]),flush=True);return json.loads(input())
    def choose(pair):return ask(pair[0]["content"],pair[1]["content"])
    outcomes={}
    with simulator_slot():
        env=football.create_environment(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],representation="raw",
              other_config_options=dict(action_set=names,game_engine_random_seed=seed,episode_number=seed%2,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0];native=env.unwrapped._env._env
            for r in rows[:i]:raw=env.step(ids[r["action"]])[0][0]
            start=state(raw,12,fs);assert start==rows[i]["state"]
            snap=env.get_state()
            for m in ("usual","recheck_once"):
                env.set_state(snap);s=start;hist=rows[:i].copy();first=None;keys_played=[];flags=[];goals=[];done=False
                for j in range(i,len(rows)):
                    if m=="usual":key=rows[j]["reply"]
                    else:
                        hist.append(dict(frame=j,state=s))
                        alternate=dict(g,features=cfg,decisions=hist)
                        follow=j<i+16 and first is None and followup(policy(alternate,j),j)
                        key=decide(alternate if j==i or follow else dict(g,decisions=hist),j,choose)
                        hist[-1].update(reply=key,action=keys[key])
                    if j<i+20:keys_played.append(key)
                    action=ids[keys[key]]
                    pre=env.get_state() if s["mode"]=="normal" and j<i+60 else None
                    obs,_,done,_=env.step(action);z=state(obs[0],12,fs)
                    if m=="usual":assert z==(rows[j+1]["state"] if j+1<len(rows) else g["final_state"])
                    if pre is not None and z["mode"]=="free_kick":
                        env.set_state(pre);native.config.offsides=False
                        try:off=int(env.step(action)[0][0]["game_mode"])==0
                        finally:native.config.offsides=True;env.set_state(pre)
                        assert state(env.step(action)[0][0],12,fs)==z
                        if off:flags.append(j)
                    if z["score"]!=s["score"]:goals.append(dict(tick=j+1,score=z["score"]))
                    if first is None:
                        side,n=z["possession"]
                        if j in flags:first=["offside",j+1,None]
                        elif z["mode"]!="normal" or z["score"]!=s["score"]:first=["stoppage",j+1,None]
                        elif side==1:first=["opponent possession",j+1,n]
                        elif side==0 and n!=start["active"]:first=["completed",j+1,n]
                    s=z
                assert done
                outcomes[m]=dict(first=first,first_keys=keys_played,early_offside_decisions=flags,goals=goals,final=s["score"])
            assert outcomes["usual"]["first"][:2]==["offside",wh+1] and outcomes["usual"]["final"]==g["score"]
            assert outcomes["usual"]["first_keys"][0]!=outcomes["recheck_once"]["first_keys"][0]
        finally:env.close();db.close()
    result=dict(seed=seed,tick=i,whistle=wh,goal=goal,starting_score=start["score"],estimated_risk=1/(1+exp(-val)),warning_threshold=1/(1+exp(-cut)),contact=detail,outcomes=outcomes)
    save(OUT/"focal"/path.name.replace("match-","seed-"),dict(records=[result]))
def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    p,_=setup();cache=DecisionCache(CACHE,"",(p.parent/"sampler-checkpoint.txt").read_text().strip())
    try:rs=collect([p],"focal",cache,OUT,__file__)
    finally:cache.db.close()
    save(OUT/"result.json",dict(method="Select the single goal in this qualification directly following our offside. Restore the exact state before the original pass and let Inkling recheck this one borderline action. Continue its normal hosted policy through full time in both branches. This case is selected after seeing the goal.",**rs[0]))
    print({m:(x["first"],x["final"]) for m,x in rs[0]["outcomes"].items()},flush=True)
if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]))
    else:main()
