"""Compare the first defensive action on the tick an opponent receives a reachable ball."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys

from audit_restart_losses import team_at_restart
from branch_guard_receiver import CACHE,FRESH,PARENT,ROOT,SCENARIO,groups
from branch_return_run import collect
from evaluate_inkling import DecisionCache,simulator_slot
from first_touch_duel import receiving
from match_store import load_match,save
from phase_controls import keys_for,native_controls,options
from player_context import messages_at
from sampling_protocol import policy_id

OUT=ROOT/"runs/tinker-imitation/concession-risk/first-touch-duel"
SPAN=100
MODES=("usual","press","slide")


def openings(g,stage):
    rows=g["decisions"]
    if stage=="diagnostic":
        audited=json.loads((OUT.parent/"guard-receiver/first-touch-opportunities.json").read_text())
        selected={tick for e in audited if e["seed"]==g["seed"] for tick,_ in e["duels"][-1:]}
        return {i:receiving(rows,i) for i in selected if i+SPAN<len(rows)}
    found={}
    previous=-SPAN
    for i in range(1,len(rows)-SPAN):
        if i-previous>=SPAN and (f:=receiving(rows,i)):
            found[i]=f
            previous=i
    return found


def engine(path,stage):
    from football_loop import football,state
    g=load_match(path)
    seed,rows,base=g["seed"],g["decisions"],g["features"]
    starts=openings(g,stage)
    records=[]
    if starts:
        cfg=dict(base,pressure=base.get("pressure",{}))
        names,ids,_=native_controls(*options(cfg))
        controls=keys_for(*options(cfg))
        cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
        assert cp==(PARENT/"sampler-checkpoint.txt").read_text().strip()
        db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
        @lru_cache(maxsize=4096)
        def choose(system,prompt):
            saved=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),prompt)).fetchone()
            if saved:
                return json.loads(saved[0])["key"]
            print(json.dumps([system,prompt]),flush=True)
            return json.loads(input())
        with simulator_slot():
            env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
                game_engine_random_seed=seed,episode_number=seed%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
            try:
                obs=env.reset()[0]
                for i,row in enumerate(rows):
                    if i in starts:
                        initial=state(obs,12,cfg)
                        assert initial==row["state"]
                        snap=env.get_state()
                        outcomes={}
                        for mode in MODES:
                            env.set_state(snap)
                            s=initial
                            history=rows[max(0,i-100):i].copy()
                            phase=True
                            regain=None
                            box=False
                            foul=penalty=False
                            release=None
                            first=None
                            for j in range(SPAN):
                                history.append(dict(state=s,frame=i+j))
                                if mode=="usual":
                                    key=rows[i+j]["reply"]
                                elif j==0:
                                    key="c" if mode=="press" else "t"
                                elif mode=="press" and "pressure" in s["sticky"] and release is None and (
                                        j>=4 or s["possession"]!=initial["possession"] or s["active"]!=initial["active"] or s["mode"]!="normal"):
                                    key="C"
                                    release=j
                                else:
                                    a,b=messages_at(dict(g,decisions=history),len(history)-1)
                                    key=choose(a["content"],b["content"])
                                if j==0:
                                    first=key
                                history[-1].update(reply=key,action=controls[key])
                                raw,_,done,_=env.step(ids[controls[key]])
                                assert not done
                                nxt=state(raw[0],12,cfg)
                                if mode=="usual":
                                    assert nxt==rows[i+j+1]["state"]
                                if mode=="press" and j==0 and nxt["mode"]=="normal" and nxt["score"]==initial["score"]:
                                    assert "pressure" in nxt["sticky"]
                                if phase:
                                    if nxt["mode"]!="normal" or nxt["score"]!=initial["score"]:
                                        phase=False
                                    elif nxt["possession"][0]==0:
                                        regain=j+1
                                        phase=False
                                    elif nxt["possession"][0]==1:
                                        box|=nxt["ball"][0]*54.4<=-37.9 and abs(nxt["ball"][1])*83.6<=20.16
                                if nxt["mode"] in ("free_kick","penalty") and team_at_restart(nxt)==1:
                                    foul=True
                                    penalty|=nxt["mode"]=="penalty"
                                s=nxt
                            outcomes[mode]=dict(gf=s["score"][0]-initial["score"][0],ga=s["score"][1]-initial["score"][1],
                                regain_tick=regain,regained=regain is not None,immediate_regain=regain is not None and regain<=10,
                                box=box,foul=foul,penalty=penalty,first=first,release=release)
                        records.append(dict(seed=seed,tick=i,**starts[i],outcomes=outcomes))
                        env.set_state(snap)
                    obs=env.step(ids[row["action"]])[0][0]
                assert state(obs,12,cfg)==g["final_state"]
            finally:
                env.close()
                db.close()
    save(OUT/stage/path.name.replace("match-","seed-"),dict(records=records))


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    sets=groups()
    cohorts=dict(diagnostic=sorted(FRESH.glob("match-*.json")),development=sets["train"][:60],reserved=sets["test"])
    assert not ({p.name for p in cohorts["development"]}&{p.name for p in cohorts["reserved"]})
    save(OUT/"design.json",dict(cohorts={k:[p.name for p in v] for k,v in cohorts.items()},seconds=SPAN/10,
        method="Use visible first touches within 3.25 m in our defensive half. Replay the identical position "
               "using the usual decision, immediate player pressure for up to 0.4 s, or one slide. After the "
               "first button continue using the same hosted player on the observed state, explicitly releasing "
               "pressure at possession or control changes. In ordinary matches select all windows separated by "
               "ten seconds. Advance only if concessions fall, goals scored and clean-window regains hold up, "
               "and penalties do not increase, in development and independent verification. Report stoppages."))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        eligible=list(MODES[1:])
        for stage,files in cohorts.items():
            examples=collect(files,stage,cache,OUT,__file__)
            totals={}
            for mode in MODES:
                t=Counter()
                for e in examples:
                    v=e["outcomes"][mode]
                    t.update(cases=1,**{k:v[k] for k in ("gf","ga","regained","immediate_regain","foul","penalty","box")})
                totals[mode]=t
            save(OUT/(stage+".json"),dict(totals=totals,examples=examples if stage=="diagnostic" else []))
            print(stage,totals,flush=True)
            if stage!="diagnostic":
                b=totals["usual"]
                eligible=[m for m in eligible if totals[m]["ga"]<b["ga"] and totals[m]["gf"]>=b["gf"]
                          and totals[m]["regained"]>=b["regained"] and totals[m]["penalty"]<=b["penalty"]]
                if not eligible:
                    save(OUT/"decision.json",dict(stopped=stage))
                    return
                eligible=[min(eligible,key=lambda m:(totals[m]["ga"],totals[m]["penalty"],-totals[m]["gf"]))]
        save(OUT/"decision.json",dict(selected=eligible[0]))
    finally:
        cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
