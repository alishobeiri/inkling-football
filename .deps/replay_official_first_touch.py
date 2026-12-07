"""Check three first-touch alternatives on the specific regains preceding official concessions."""
from functools import lru_cache
from math import dist
import json
from pathlib import Path
import sqlite3
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from compare_two_release_routes import OUT as PARENT
from evaluate_inkling import DecisionCache,simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from match_store import load_match,save
from pass_release_routes import route
from passing_targets import held_key
from sampling_protocol import policy_id
from short_pass_projection import UNIT,projected
from shot_preparation import metres

OUT=PARENT/"trapped-regains"


def buttons(s):
    n=s["active"];me=metres(s["ours"][n])
    rivals=[projected(s,"theirs",j,4) for j,on in enumerate(s["theirs_active"]) if on]
    exits=[];passes=[]
    for key,(dx,dy) in UNIT.items():
        loc=(me[0]+2.5*dx,me[1]+2.5*dy)
        if abs(loc[1])>32 or loc[0]<-50:continue
        clearance=min(dist(loc,q) for q in rivals)
        exits.append((clearance+.25*dx,key))
        p=route(s,key,"p")
        if p and not p["offside"] and p["shirt"]!=0 and p["lane"]>=1.5 and p["room"]>=2.5:
            passes.append((min(p["room"],8)+min(p["lane"],5)+.04*max(-15,min(p["gain"],20)),key,p["shirt"]))
    _,escape=max(exits)
    return escape,max(passes) if passes else None


def engine(path,group):
    from football_loop import state
    from passing_target_comparison import decide
    g=load_match(path);rs=g["decisions"];fs=g["features"]
    cases=[r for r in json.loads((PARENT/"official-trap-review.json").read_text())["cases"] if r["seed"]==g["seed"]]
    starts={r["trap_tick"]-2:r for r in cases}
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=4096)
    def get(system,obs):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),obs)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        print(json.dumps([system,obs]),flush=True);return json.loads(input())
    def choose(pair):return get(pair[0]["content"],pair[1]["content"])
    rec=[]
    with simulator_slot():
        env,keys,ids=setup(g,path)
        try:
            raw=env.reset()[0]
            for i,r in enumerate(rs[:max(starts)+1]):
                if i in starts:
                    initial=state(raw,12,fs);assert initial==r["state"]
                    snap=env.get_state();escape,outlet=buttons(initial);n=initial["active"];arms={}
                    modes=["usual","release sprint","turn into space"]+(["short outlet"] if outlet else [])
                    for mode in modes:
                        trial,_,_=setup(g,path)
                        try:
                            trial.reset();trial.set_state(snap);s=initial;hist=rs[:i].copy();seq=[];early=0;events=[];checks={};requested=False
                            for j in range(i,min(len(rs),i+300)):
                                age=j-i;forced=None
                                if mode=="release sprint" and age==0:forced="R"
                                if mode=="turn into space" and age<5 and s["active"]==n and s["mode"]=="normal" and s["possession"][0]!=1:forced=escape
                                if mode=="short outlet" and age<7 and s["active"]==n and s["mode"]=="normal" and s["possession"][0]!=1:
                                    forced=outlet[1]
                                    if age>=1 and s["possession"]==[0,n] and not requested:
                                        forced="p";requested=True
                                hist.append(dict(state=s,frame=j))
                                if mode=="usual":
                                    assert s==rs[j]["state"];key=rs[j]["reply"]
                                elif forced is None:key=decide(dict(g,decisions=hist),j,choose)
                                else:key=forced
                                hist[-1].update(reply=key,action=keys[key]);seq.append(key)
                                obs=trial.step(ids[keys[key]])[0][0];after=state(obs,12,fs)
                                if after["score"]!=s["score"]:events.append([age+1,*after["score"]])
                                if age<20:early+=after["possession"][0]==0
                                s=after
                                if age in (0,19,99) or j==min(len(rs),i+300)-1:checks[str(age+1)]=state_hash(s)
                            arms[mode]=dict(goals=[s["score"][k]-initial["score"][k] for k in (0,1)],events=events,own_ticks_first_2s=early,
                                            buttons="".join(seq),requested_short=requested,checks=checks)
                            if mode=="usual":assert any(i+e[0]==starts[i]["goal_tick"] for e in events)
                        finally:trial.close()
                    rec.append(dict(seed=g["seed"],start=i,shirt=n,escape=escape,outlet=outlet,arms=arms))
                raw=env.step(ids[r["action"]])[0][0]
        finally:env.close();db.close()
    save(OUT/group/path.name.replace("match-","seed-"),dict(records=rec))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    else:
        from dotenv import load_dotenv
        load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
        rows=json.loads((PARENT/"official-trap-review.json").read_text())["cases"]
        frozen_json(OUT/"design.json",dict(method="Exploratory, selected because the recorded goal followed our native trap. Restore the state two ticks before that trap; keep normal play, release sprint once, turn into projected space for at most five ticks, or aim for an open outfield ground outlet and request a short pass after gaining possession. Resume the same hosted player. Track the next 30 simulated seconds or the final whistle.",rows=rows))
        q=json.loads((PARENT/"qualification.json").read_text());folder=Path(q["path"])
        paths=[folder/f"match-{s}.json" for s in sorted({r["seed"] for r in rows})]
        cache=DecisionCache(CACHE,"",(folder/"sampler-checkpoint.txt").read_text().strip())
        try:records=collect(paths,"replays",cache,OUT,__file__)
        finally:cache.db.close()
        summary=[dict(seed=r["seed"],start=r["start"],goals={m:a["goals"] for m,a in r["arms"].items()},ticks_with_ball={m:a["own_ticks_first_2s"] for m,a in r["arms"].items()}) for r in records]
        save(OUT/"results.json",summary);print(summary,flush=True)
