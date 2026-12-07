"""Compare both prompts from exactly the same positions, including successful ordinary defenses."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audit_hard_final_pass import HARD,NEW
from branch_return_run import collect
from compare_dribble_pursuit import OUT,SOURCE,SYSTEM
from diagnose_frozen_difficulty import CACHE
from dribble_pursuit import briefing
from evaluate_inkling import DecisionCache,simulator_slot
from match_store import load_match,save
from phase_controls import keys_for,native_controls,options
from player_context import messages_at
from sampling_protocol import policy_id

HORIZON=75
MODES=("usual","meet","block")

def openings(g,configs):
    points=[]
    rows=g["decisions"]
    for i in range(len(rows)-HORIZON):
        if points and i-points[-1]<HORIZON:continue
        if any(briefing(dict(g,features=configs[m]),i) for m in MODES[1:]):
            points.append(i)
    return points


def engine(path,group):
    from football_loop import football,state
    g=load_match(path)
    rows,fs,seed=g["decisions"],g["features"],g["seed"]
    configs={m:dict(fs,dribble_pursuit=dict(mode=m,system=SYSTEM)) for m in MODES[1:]}
    starts=set(openings(g,configs))
    names,ids,_=native_controls(*options(fs))
    keys=keys_for(*options(fs))
    settings=json.loads((path.parent/"settings.json").read_text())
    scenario=settings["scenario"]
    assert scenario=="11_vs_11_hard_stochastic"
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=8192)
    def choose(a,b):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,a),b)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        print(json.dumps([a,b]),flush=True)
        return json.loads(input())
    events=[]
    with simulator_slot():
        env=football.create_environment(env_name=scenario,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
        try:
            obs=env.reset()[0]
            for i,row in enumerate(rows):
                if i in starts:
                    start=row["state"]
                    assert state(obs,12,fs)==start
                    snap=env.get_state()
                    outcomes={}
                    for m in MODES:
                        env.set_state(snap)
                        s=start
                        hist=rows[:i].copy()
                        regained=None
                        changed=None
                        entered=False
                        original=True
                        for j in range(HORIZON):
                            t=i+j
                            if m=="usual":
                                key=rows[t]["reply"]
                            else:
                                hist.append(dict(frame=t,state=s))
                                msg=messages_at(dict(g,features=configs[m],decisions=hist),len(hist)-1)
                                key=choose(msg[0]["content"],msg[1]["content"])
                                hist[-1].update(reply=key,action=keys[key])
                                if changed is None:
                                    assert s==rows[t]["state"]
                                    if key!=rows[t]["reply"]:changed=j
                            nobs,_,done,_=env.step(ids[keys[key]])
                            assert not done
                            s=state(nobs[0],12,fs)
                            if m=="usual":assert s==rows[t+1]["state"]
                            if original:
                                if s["possession"][0]==0 and s["mode"]=="normal" and s["score"]==start["score"]:
                                    regained=j+1
                                entered|=s["possession"][0]==1 and s["ball"][0]*54.4<=-37.9 and abs(s["ball"][1])*83.6<=20.16
                                original=(regained is None and s["mode"]=="normal" and s["score"]==start["score"])
                        outcomes[m]=dict(gf=s["score"][0]-start["score"][0],ga=s["score"][1]-start["score"][1],
                                         box=entered,regained=regained,first_changed_tick=changed)
                    events.append(dict(seed=seed,tick=i,outcomes=outcomes))
                    env.set_state(snap)
                obs=env.step(ids[row["action"]])[0][0]
            assert state(obs,12,fs)==g["final_state"]
        finally:
            env.close()
            db.close()
    save(OUT/group/path.name.replace("match-","seed-"),dict(records=events))


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    paths=sorted(HARD.glob("match-*.json"))+sorted((NEW/"hard/usual").glob("match-*.json"))
    assert len(paths)==len(set(p.name for p in paths))==40
    save(OUT/"window-design.json",dict(seeds=[p.name for p in paths],window_ticks=HORIZON,
         method="Fork each first eligible hard frame, leaving 7.5 seconds between samples. Apply each whole prompt to its own trajectory. Replay every original action and verify the baseline state after every tick. Count every eligible window regardless of its eventual outcome."))
    cache=DecisionCache(CACHE,"",(SOURCE/"sampler-checkpoint.txt").read_text().strip())
    try:
        cases=collect(paths,"paired-windows",cache,OUT,__file__)
    finally:
        cache.db.close()
    sums={}
    for m in MODES:
        c=Counter()
        for e in cases:
            z=e["outcomes"][m]
            base=e["outcomes"]["usual"]
            c.update(windows=1,changed=z["first_changed_tick"] is not None,ga=z["ga"],gf=z["gf"],box=z["box"],
                     regains=z["regained"] is not None,saved=base["ga"]>z["ga"],new_concession=base["ga"]<z["ga"])
        sums[m]=c
    save(OUT/"paired-windows.json",dict(results=sums,events=cases))
    print(sums,flush=True)

if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    else:main()
