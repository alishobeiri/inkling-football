"""Test the reach of a single changed action before and after actual scoring turnovers."""
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys

from action_availability import inactive_buttons
from audit_defensive_choices import scoring_attacks
from branch_runner_or_carrier import CACHE, PARENT, ROOT, SCENARIO
from branch_return_run import collect
from evaluate_inkling import DecisionCache, simulator_slot
from match_store import load_match, save
from phase_controls import keys_for, native_controls, options
from player_context import ACTION_KEYS, messages_at
from sampling_protocol import policy_id

LATEST = ROOT/"runs/staged-reliability/medium/20261203T013244629722Z"
OUT = LATEST/"replay-scoring-recoveries"


def examples(g):
    review = json.loads((LATEST/"own-half-goal-review.json").read_text())["offside"]["matches"]
    group = next(r for r in review if r["seed"]==g["seed"])
    rows = g["decisions"]+[dict(state=g["final_state"])]
    phases = scoring_attacks(g)[0]
    goals = {r["tick"]:r["goal_tick"] for r in phases}
    found = [dict(start=r["start"], shirt=r["shirt"], goal=goals[r["tick"]], kind="opponent took possession")
             for r in group["scoring_losses"]]
    for i in range(1,len(rows)):
        if rows[i]["state"]["score"][1]==rows[i-1]["state"]["score"][1] or i in goals.values():
            continue
        last = i-1
        while last>=0 and rows[last]["state"]["possession"][0]==-1 and rows[last]["state"]["mode"]=="normal":
            last -= 1
        s = rows[last]["state"]
        if s["mode"]!="normal" or s["possession"][0]!=0 or s["ball"][0]>=0:
            continue
        start = last
        while start and rows[start-1]["state"]["possession"]==s["possession"] and rows[start-1]["state"]["mode"]=="normal":
            start-=1
        found.append(dict(start=start,shirt=s["possession"][1],goal=i,kind="our last observed possession"))
    return found


def engine(path, stage):
    from football_loop import football, state
    g=load_match(path)
    rows, fs, seed=g["decisions"],g["features"],g["seed"]
    events=examples(g)
    starts={e["start"]-lag:(e,lag) for e in events for lag in (0,5)}
    records=[]
    if starts:
        names,ids,_=native_controls(*options(fs))
        keys=keys_for(*options(fs))
        model=(path.parent/"sampler-checkpoint.txt").read_text().strip()
        assert model==(PARENT/"sampler-checkpoint.txt").read_text().strip()
        db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
        @lru_cache(maxsize=4096)
        def choose(system,observation):
            hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",
                           (policy_id(model,system),observation)).fetchone()
            if hit:
                return json.loads(hit[0])["key"]
            print(json.dumps([system,observation]),flush=True)
            return json.loads(input())
        with simulator_slot():
            env=football.create_environment(env_name=SCENARIO, representation="raw", other_config_options=dict(
                game_engine_random_seed=seed,episode_number=seed%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
            try:
                obs=env.reset()[0]
                for i,row in enumerate(rows):
                    if i in starts:
                        base=state(obs,12,fs)
                        assert base==row["state"]
                        incident,lag=starts[i]
                        snap=env.get_state()
                        end=min(len(rows),incident["goal"]+30)
                        actions=[row["reply"]]+[k for k in ACTION_KEYS if k!=row["reply"] and k not in inactive_buttons(base)]
                        branches={}
                        for key in actions:
                            env.set_state(snap)
                            s=base
                            hist=rows[:i].copy()
                            first_different=None
                            ga=None
                            for j in range(i,end):
                                hist.append(dict(state=s,frame=j))
                                if j==i:
                                    button=key
                                elif key==row["reply"]:
                                    button=rows[j]["reply"]
                                else:
                                    a,b=messages_at(dict(g,decisions=hist),j)
                                    button=choose(a["content"],b["content"])
                                hist[-1].update(reply=button,action=keys[button])
                                batch,_,_,_=env.step(ids[keys[button]])
                                s=state(batch[0],12,fs)
                                original=rows[j+1]["state"] if j+1<len(rows) else g["final_state"]
                                if key==row["reply"]:
                                    assert s==original
                                if s!=original and first_different is None:
                                    first_different=j+1-i
                                if ga is None and s["score"][1]>base["score"][1]:
                                    ga=j+1
                            branches[key]=dict(conceded=ga,first_different_observation=first_different,
                                               end_score=s["score"])
                        assert branches[row["reply"]]["conceded"]==incident["goal"]
                        records.append(dict(seed=seed,tick=i,**incident,frames_before_touch=lag,
                                            original_key=row["reply"],controlled=base["active"],branches=branches))
                        env.set_state(snap)
                    obs=env.step(ids[row["action"]])[0][0]
                assert state(obs,12,fs)==g["final_state"]
            finally:
                env.close()
                db.close()
    save(OUT/stage/path.name.replace("match-","seed-"),dict(records=records))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        OUT.mkdir(exist_ok=True)
        save(OUT/"design.json",dict(method="For every own-half scoring loss and every goal following our last "
             "registered possession, fork the exact native match at first possession or half a second beforehand. "
             "Test each available standard single button, then hand back immediately to the same hosted Inkling "
             "policy. Reproduce every baseline observation. Count any new concession before the original goal time "
             "plus three seconds. Retrospective diagnostics only."))
        cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
        try:
            cases=collect(sorted(LATEST.glob("match-*.json")),"events",cache,OUT,__file__)
        finally:
            cache.db.close()
        summary=[]
        for r in cases:
            saved=[k for k,o in r["branches"].items() if o["conceded"] is None]
            summary.append({k:v for k,v in r.items() if k!="branches"} | dict(tried=len(r["branches"]),avoided=saved))
        save(OUT/"findings.json",dict(examples=summary))
        print([(r["seed"],r["tick"],r["frames_before_touch"],len(r["avoided"]),r["tried"]) for r in summary])
