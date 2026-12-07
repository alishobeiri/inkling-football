"""Compare releasing sprint before a close challenge versus on the first touch of a regain."""
from collections import Counter
from functools import lru_cache
import json
from math import dist
from pathlib import Path
import sqlite3
import sys

from audit_last_control import LATEST,losses
from branch_guard_receiver import CACHE,PARENT,ROOT,SCENARIO,groups
from branch_return_run import collect
from evaluate_inkling import DecisionCache,simulator_slot
from match_store import load_match,save
from phase_controls import keys_for,native_controls,options
from player_context import messages_at
from sampling_protocol import policy_id
from tackle_recovery import challenge
from tactical_context import xy

OUT=ROOT/"runs/tinker-imitation/concession-risk/tackle-speed"
SPAN=150
MODES=("usual","before","after")


def openings(g,stage):
    rows=g["decisions"]
    if stage=="diagnostic":
        out={}
        for e in losses(g):
            if not e["goal"] or e["previous"]!="regain":
                continue
            t=e["first_control"]
            for i in range(t-1,max(0,t-15),-1):
                if i+SPAN<len(rows) and (f:=challenge(rows,i)):
                    out[i]=dict(f,goal=e["goal_tick"])
                    break
        return out
    out={}
    last=-SPAN
    for i in range(1,len(rows)-SPAN):
        if i-last>=SPAN and (f:=challenge(rows,i)):
            out[i]=f
            last=i
    return out


def engine(path,stage):
    from football_loop import football,state
    g=load_match(path)
    rows,seed,fs=g["decisions"],g["seed"],g["features"]
    starts=openings(g,stage)
    records=[]
    if starts:
        action_set,ids,_=native_controls(*options(fs))
        keys=keys_for(*options(fs))
        cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
        assert cp==(PARENT/"sampler-checkpoint.txt").read_text().strip()
        db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
        @lru_cache(maxsize=4096)
        def choose(a,b):
            hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,a),b)).fetchone()
            if hit:
                return json.loads(hit[0])["key"]
            print(json.dumps([a,b]),flush=True)
            return json.loads(input())
        with simulator_slot():
            env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
                game_engine_random_seed=seed,episode_number=seed%2,action_set=action_set,render_resolution_x=960,render_resolution_y=540))
            try:
                raw=env.reset()[0]
                for i,row in enumerate(rows):
                    if i in starts:
                        first=state(raw,12,fs)
                        assert first==row["state"]
                        snap=env.get_state()
                        all_outcomes={}
                        for mode in MODES:
                            env.set_state(snap)
                            s=first
                            history=rows[max(0,i-100):i].copy()
                            regain=brake=None
                            regain_shirt=None
                            tracking=True
                            secured=False
                            held=0
                            cap=True
                            for j in range(SPAN):
                                history.append(dict(state=s,frame=i+j))
                                if mode=="usual":
                                    key=rows[i+j]["reply"]
                                elif brake is None and ((mode=="before" and j==0) or
                                        (mode=="after" and regain==j and s["possession"]==[0,first["active"]]
                                         and s["active"]==first["active"] and "sprint" in s["sticky"])):
                                    key="R"
                                    brake=j
                                else:
                                    a,b=messages_at(dict(g,decisions=history),len(history)-1)
                                    key=choose(a["content"],b["content"])
                                    if brake is not None and cap:
                                        cap=(s["active"]==first["active"] and s["mode"]=="normal" and s["score"]==first["score"]
                                             and j-brake<=7 and dist(xy(s["ours"][s["active"]]),xy(s["ball"]))*54.4<=4.5)
                                        if cap and key=="r":
                                            key="5"
                                history[-1].update(reply=key,action=keys[key])
                                obs,_,done,_=env.step(ids[keys[key]])
                                assert not done
                                s=state(obs[0],12,fs)
                                if mode=="usual":
                                    assert s==rows[i+j+1]["state"]
                                if j==brake:
                                    assert "sprint" not in s["sticky"]
                                if not tracking:
                                    continue
                                if s["mode"]!="normal" or s["score"]!=first["score"]:
                                    tracking=False
                                elif regain is None:
                                    if j>=12 or s["possession"][0]==1 and s["possession"][1]!=first["possession"][1]:
                                        tracking=False
                                    elif s["possession"][0]==0:
                                        regain=j+1
                                        regain_shirt=s["possession"][1]
                                        held=1
                                else:
                                    side,owner=s["possession"]
                                    if side==1 or j-regain>=24:
                                        tracking=False
                                    else:
                                        held=held+1 if side==0 else 0
                                        if held>=8 or side==0 and owner!=regain_shirt:
                                            secured=True
                                            tracking=False
                            all_outcomes[mode]=dict(gf=s["score"][0]-first["score"][0],ga=s["score"][1]-first["score"][1],
                                regained=regain is not None,secured=secured,braked=brake is not None)
                        records.append(dict(seed=seed,tick=i,**starts[i],outcomes=all_outcomes))
                        env.set_state(snap)
                    raw=env.step(ids[row["action"]])[0][0]
                assert state(raw,12,fs)==g["final_state"]
            finally:
                env.close()
                db.close()
    save(OUT/stage/path.name.replace("match-","seed-"),dict(records=records))


def main():
    OUT.mkdir(exist_ok=True)
    sets=groups()
    cohorts=dict(diagnostic=sorted((LATEST/"paired-switch-only").glob("match-*.json")),
                 development=sets["train"][:40],confirmation=sets["test"])
    save(OUT/"design.json",dict(cohorts={k:[p.name for p in v] for k,v in cohorts.items()},
         protocol="When a sprinting outfielder is closing within 3 m of a dribbler in our half or midfield, "
                  "compare ordinary play, releasing sprint now, and releasing it only upon a regain within "
                  "1.2 seconds. Suppress sprint reapplication alone for at most 0.7 seconds while still near "
                  "the ball. Restore the same native state before each branch and use the original hosted "
                  "policy for the other actions. Secure regains require eight control ticks or transfer to "
                  "another teammate before loss. Confirm a timing if it improves secure regains or reduces "
                  "concessions and gives up neither secure regains nor either goal total over 15 seconds."))
    survivors=set(MODES[1:])
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        for stage,files in cohorts.items():
            rec=collect(files,stage,cache,OUT,__file__)
            summary={m:Counter() for m in MODES}
            for e in rec:
                for m in MODES:
                    summary[m].update(cases=1,**e["outcomes"][m])
            save(OUT/(stage+".json"),dict(totals=summary,examples=rec if stage=="diagnostic" else []))
            print(stage,summary,flush=True)
            if stage!="diagnostic":
                b=summary["usual"]
                survivors={m for m in survivors if summary[m]["braked"] and summary[m]["gf"]>=b["gf"]
                           and summary[m]["ga"]<=b["ga"] and summary[m]["secured"]>=b["secured"]
                           and (summary[m]["ga"]<b["ga"] or summary[m]["secured"]>b["secured"])}
                if not survivors:
                    break
        save(OUT/"decision.json",dict(survivors=sorted(survivors)))
    finally:
        cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
