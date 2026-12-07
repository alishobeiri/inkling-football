"""Replay different first-touch decisions at the same contested balls, including successful escapes."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import sqlite3
import sys

from branch_return_run import collect
from compare_dribble_pursuit import ROOT, CACHE
from contested_outlet import SYSTEM, first, plan
from evaluate_inkling import DecisionCache, simulator_slot
from match_store import load_match, save
from pass_review import decide
from phase_controls import keys_for, native_controls, options
from sampling_protocol import policy_id

OFFICIAL=ROOT/"runs/staged-reliability/medium/20261203T082442353692Z"
BASE=ROOT/"runs/hard-development/offside-attempt-risk/complete-review"
OUT=ROOT/"runs/hard-development/contested-first-touch"
MODES=("usual","short","wide","protect")
SPAN=100

def positions(game,group):
    rows=game["decisions"]
    if group=="focal":
        cases=json.loads((OFFICIAL/"concession-review/turnover-actions.json").read_text())
        result={}
        for case in cases:
            if case["seed"]!=game["seed"]:continue
            end=case["turnover_tick"]
            points=[i for i in range(max(case["our_last_spell_from"]-12,end-45,0),end+1) if first(rows,i)]
            if points:result[points[-1]]=case["goal_tick"]
        return result
    result={}
    for i in range(1,len(rows)-SPAN):
        if result and i-next(reversed(result))<SPAN:continue
        if first(rows,i):result[i]=None
    return result

def engine(path,group,*,modes=MODES,feature="contested_outlet",system=SYSTEM,output=OUT):
    from football_loop import football,state
    g=load_match(path)
    rows=g["decisions"];fs=g["features"];seed=g["seed"]
    points=positions(g,group)
    name,ids,_=native_controls(*options(fs));keys=keys_for(*options(fs))
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=4096)
    def choose(system,observation):
        record=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),observation)).fetchone()
        if record:return json.loads(record[0])["key"]
        print(json.dumps([system,observation]),flush=True)
        return json.loads(input())
    def sample(pair):return choose(pair[0]["content"],pair[-1]["content"])
    records=[]
    if not points:
        save(output/group/path.name.replace("match-","seed-"),dict(records=[]))
        return
    with simulator_slot():
        env=football.create_environment(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],representation="raw",
            other_config_options=dict(action_set=name,game_engine_random_seed=seed,episode_number=seed%2,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for i,r in enumerate(rows):
                if i in points:
                    snap=env.get_state();initial=r["state"]
                    assert state(raw,12,fs)==initial
                    outcomes={}
                    for mode in modes:
                        cfg=fs if mode=="usual" else {**fs,feature:dict(mode=mode,system=system)}
                        env.set_state(snap);z=initial;hist=rows[:i].copy();touch=0;own=False;secured=False
                        spell=None;initial_key=None;last_ours=0;exited=False;lost=False
                        for j in range(i,min(len(rows),i+SPAN)):
                            if mode=="usual":
                                key=rows[j]["reply"]
                            else:
                                hist.append(dict(frame=j,state=z))
                                key=decide(dict(g,decisions=hist,features=cfg if j<i+11 else fs),j,sample)
                                hist[-1].update(reply=key,action=keys[key])
                            if initial_key is None:initial_key=key
                            z=state(env.step(ids[keys[key]])[0][0],12,fs)
                            if mode=="usual":
                                expected=rows[j+1]["state"] if j+1<len(rows) else g["final_state"]
                                assert z==expected
                            if z["score"]!=initial["score"]:break
                            if spell is not None:continue
                            if z["mode"]!="normal":spell=z["mode"];continue
                            side,who=z["possession"]
                            if side==0:
                                own=True;last_ours=j+1-i;touch+=1
                                if touch>=5 or who!=initial["active"]:secured=True
                                if z["ball"][0]>=0:exited=True
                            elif side==1:
                                spell="their_control";lost=own
                        outcomes[mode]=dict(first=initial_key,secured=secured,own=own,retained_ticks=last_ours,
                               exited=exited,lost=lost,gf=z["score"][0]-initial["score"][0],ga=z["score"][1]-initial["score"][1])
                    if points[i] is not None:assert outcomes["usual"]["ga"]==1
                    records.append(dict(seed=seed,tick=i,goal=points[i],x_m=round(initial["ball"][0]*54.4,1),
                        target=plan(rows,i,"short"),outcomes=outcomes))
                    env.set_state(snap)
                raw=env.step(ids[r["action"]])[0][0]
            assert state(raw,12,fs)==g["final_state"]
        finally:env.close();db.close()
    save(output/group/path.name.replace("match-","seed-"),dict(records=records))

def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    if not (OUT/"design.json").exists():
        save(OUT/"design.json",dict(horizon=SPAN,arms=MODES,
            method="A controlled outfielder and an opponent both within playing range in our half, ball loose or newly won. Fork at the first observable opportunity. Compare the same frozen hosted player with a first-time ground outlet, a wide clearance, or a close-control option for the first 11 ticks. Then resume its usual policy. The original path must replay exactly. Include successes and losses, space starts by 100 ticks. Reserve confirmation seeds before checking them.",
            groups={"development":"First 12 hard and first 10 medium confirmation/incumbent offside-aware games in seed order (16245 onward).","reserve":"First 12 hard and 10 medium games from the separate development/guard archive (16225 onward), disjoint from the training games.","focal":"Last eligible contest before each of the six official medium scoring turnovers."},
            selection="Fewer total concessions or more clean exits (win control and carry to halfway) with no additional concessions, no fewer goals for and at least as many secure recoveries on development. Retest eligible arms on distinct archived games, then in fresh full matches."))
    source=BASE/"confirmation/medium/guard"
    cache=DecisionCache(CACHE,"",(source/"sampler-checkpoint.txt").read_text().strip())
    try:
        totals={}
        for level in (("focal",) if stage=="focal" else ("medium","hard")):
            if stage=="focal":
                seeds={c["seed"] for c in json.loads((OFFICIAL/"concession-review/turnover-actions.json").read_text())}
                paths=[OFFICIAL/f"match-{s}.json" for s in sorted(seeds)];group="focal"
            else:
                count=10 if level=="medium" else 12
                if stage=="development":
                    folder=BASE/"confirmation"/level/"guard";paths=sorted(folder.glob("match-*.json"))[:count]
                elif stage=="reserve":
                    folder=BASE/"development"/level/"guard";paths=sorted(folder.glob("match-*.json"))[:count]
                else:raise ValueError(stage)
                group=stage+"-"+level
            records=collect(paths,group,cache,OUT,__file__)
            totals[level]={m:dict(Counter({k:sum(r["outcomes"][m][k] for r in records) for k in ("secured","own","retained_ticks","exited","lost","gf","ga")}),
                                 changed_first=sum(r["outcomes"][m]["first"]!=r["outcomes"]["usual"]["first"] for r in records),n=len(records)) for m in MODES}
            print(group,totals[level],flush=True)
        save(OUT/(stage+".json"),totals)
    finally:cache.db.close()

if __name__=="__main__":
    if sys.argv[1]=="--engine":engine(Path(sys.argv[2]),sys.argv[3])
    else:run(sys.argv[1])
