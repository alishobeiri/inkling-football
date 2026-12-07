"""Measure a two-player high press and screening alone from identical build-up positions."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys

from branch_guard_receiver import CACHE,PARENT,SCENARIO,groups
from branch_return_run import collect
from defensive_intent import GUIDE,briefing,high_trap,trap_trigger
from defensive_switch import SWITCH_RULES
from evaluate_inkling import DecisionCache,simulator_slot
from match_store import load_match,save
from phase_controls import keys_for,native_controls,options
from player_context import messages_at,system_prompt
from press_continuation import briefing as continuation
from pressure_controls import PRESSURE_RULES
from sampling_protocol import MENU_SUFFIX,policy_id
from test_defensive_intent import OUT as EXPERIMENT

OUT=EXPERIMENT/"same-position"
SPAN=120
MODES=("usual","screen","brief","commit")


def engine(path,stage):
    from football_loop import football,state
    g=load_match(path)
    rows,seed,base=g["decisions"],g["seed"],g["features"]
    starts={}
    for i in range(1,len(rows)-SPAN):
        if starts and i-next(reversed(starts))<SPAN:
            continue
        if ((trigger:=trap_trigger(rows,i)) and (stage!="backpass-confirmation" or trigger=="back pass")
                and (trap:=high_trap(rows[i]["state"]))):
            starts[i]=dict(trigger=trigger,**trap)
    records=[]
    if starts:
        system="\n".join((system_prompt(12,SCENARIO,1,GUIDE),PRESSURE_RULES,SWITCH_RULES))+MENU_SUFFIX
        fs=dict(base,defensive_intent=dict(system=system,mode="high"))
        names,ids,_=native_controls(*options(fs))
        keys=keys_for(*options(fs))
        cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
        assert cp==(PARENT/"sampler-checkpoint.txt").read_text().strip()
        db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
        @lru_cache(maxsize=4096)
        def choose(a,b):
            saved=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,a),b)).fetchone()
            if saved:
                return json.loads(saved[0])["key"]
            print(json.dumps([a,b]),flush=True)
            return json.loads(input())
        with simulator_slot():
            env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
                game_engine_random_seed=seed,episode_number=seed%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
            try:
                obs=env.reset()[0]
                for i,row in enumerate(rows):
                    if i in starts:
                        first=state(obs,12,fs)
                        assert first==row["state"]
                        snap=env.get_state()
                        outcomes={}
                        for m in MODES:
                            env.set_state(snap)
                            s=first
                            history=rows[max(0,i-100):i].copy()
                            phase=True
                            regain=high=escape=False
                            on=m in ("brief","commit")
                            for j in range(SPAN):
                                hist=dict(g,decisions=history)
                                with_press=dict(hist,features=fs)
                                history.append(dict(frame=i+j,state=s))
                                t=len(history)-1
                                if m=="usual":
                                    key=rows[i+j]["reply"]
                                elif j==0:
                                    key="b" if on else starts[i]["screen"]
                                else:
                                    cue=None
                                    if on and m=="commit":
                                        cue=continuation(with_press,t)
                                    if on and not cue and "team_pressure" in s["sticky"]:
                                        cue=briefing(with_press,t)
                                    if cue:
                                        key=choose(system,cue[0])
                                    else:
                                        on=False
                                        a,b=messages_at(hist,t)
                                        key=choose(a["content"],b["content"])
                                history[-1].update(reply=key,action=keys[key])
                                raw,_,done,_=env.step(ids[keys[key]])
                                assert not done
                                s=state(raw[0],12,fs)
                                if m=="usual":
                                    assert s==rows[i+j+1]["state"]
                                if j==0 and m in ("brief","commit") and s["mode"]=="normal" and s["score"]==first["score"]:
                                    assert "team_pressure" in s["sticky"]
                                if phase and (s["mode"]!="normal" or s["score"]!=first["score"]):
                                    phase=False
                                if phase and s["possession"][0]==0:
                                    regain=True
                                    high=s["ball"][0]>=.30
                                    phase=False
                                if phase and s["possession"][0]==1 and s["ball"][0]<=0:
                                    escape=True
                                    phase=False
                            outcomes[m]=dict(gf=s["score"][0]-first["score"][0],ga=s["score"][1]-first["score"][1],
                                             regain=regain,high_regain=high,escape=escape)
                        records.append(dict(seed=seed,tick=i,**starts[i],outcomes=outcomes))
                        env.set_state(snap)
                    obs=env.step(ids[row["action"]])[0][0]
                assert state(obs,12,fs)==g["final_state"]
            finally:
                env.close()
                db.close()
    save(OUT/stage/path.name.replace("match-","seed-"),dict(records=records))


def main():
    OUT.mkdir(exist_ok=True)
    sets=groups()
    cohorts=dict(development=sets["train"][:40],confirmation=sets["test"])
    save(OUT/"design.json",dict(cohorts={k:[p.name for p in v] for k,v in cohorts.items()},seconds=SPAN/10,
         method="Select wide receptions or backward passes with a reachable outlet, teammate and central cover. "
                "Restore the exact original position before normal play, one screening step alone, a forced initial "
                "call with hosted follow-up, or the same initial call with optional renewal. After exit resume the same "
                "hosted player. Compare goals, recoveries before escape to midfield and high regains. Split by "
                "back pass and wide reception. Confirm a trigger only if it improves regains high, preserves goal "
                "totals and does not allow more escapes against ordinary play and screening the outlet alone."))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    survivors={(k,m) for k in ("back pass","wide reception") for m in ("brief","commit")}
    try:
        for stage,files in cohorts.items():
            cases=collect(files,stage,cache,OUT,__file__)
            totals={}
            for trigger in ("back pass","wide reception"):
                totals[trigger]={}
                for m in MODES:
                    c=Counter()
                    for r in cases:
                        if r["trigger"]==trigger:
                            c.update(n=1,**r["outcomes"][m])
                    totals[trigger][m]=c
                controls=totals[trigger]
                for m in ("brief","commit"):
                    c=controls[m]
                    if not all(c["high_regain"]>b["high_regain"] and c["ga"]<=b["ga"] and c["gf"]>=b["gf"]
                               and c["escape"]<=b["escape"] for b in (controls["usual"],controls["screen"])):
                        survivors.discard((trigger,m))
            save(OUT/(stage+".json"),dict(totals=totals,survivors=sorted(survivors)))
            print(stage,totals,sorted(survivors),flush=True)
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
