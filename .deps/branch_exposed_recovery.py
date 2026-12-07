"""Learn first-touch preferences from paired native outcomes when defensive cover is thin."""
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys

from branch_runner_or_carrier import CACHE, PARENT, SCENARIO
from branch_return_run import collect
from evaluate_inkling import DecisionCache, simulator_slot
from exposed_recovery import alternatives,field_vector,first_touch
from match_store import load_match,save
from phase_controls import keys_for,native_controls,options
from player_context import messages_at
from replay_recovery_phases import scoring_loss
from replay_scoring_regains import LATEST
from sampling_protocol import policy_id
from test_archived_tactics_together import OUT as LEAGUE
from test_exposed_recovery import OUT as PROJECT

OUT=PROJECT/"matched-action-values"
HORIZON=250


def engine(path,stage):
    from football_loop import football,state
    game=load_match(path)
    fs,rows,seed=game["features"],game["decisions"],game["seed"]
    assert fs==json.loads((LATEST/"features.json").read_text())
    starts={}
    last=-HORIZON
    for i in range(1,len(rows)-HORIZON):
        if i-last>=HORIZON and (f:=first_touch(rows,i)):
            starts[i]=f
            last=i
    records=[]
    if starts:
        names,ids,_=native_controls(*options(fs))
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
                game_engine_random_seed=seed,episode_number=seed%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
            try:
                obs=env.reset()[0]
                for i,row in enumerate(rows):
                    if i in starts:
                        s=state(obs,12,fs)
                        assert s==row["state"]
                        snap=env.get_state()
                        f=starts[i]
                        buttons=dict(usual=row["reply"],**alternatives(s,f))
                        outcomes={}
                        for k in dict.fromkeys(v for v in buttons.values() if v):
                            env.set_state(snap)
                            hist=rows[:i].copy()
                            trace=[s]
                            for h in range(HORIZON):
                                hist.append(dict(state=trace[-1],frame=i+h))
                                if k==buttons["usual"]:
                                    key=rows[i+h]["reply"]
                                elif not h:
                                    key=k
                                else:
                                    a,b=messages_at(dict(game,decisions=hist),i+h)
                                    key=choose(a["content"],b["content"])
                                hist[-1].update(reply=key,action=keys[key])
                                batch,_,done,_=env.step(ids[keys[key]])
                                assert not done
                                trace.append(state(batch[0],12,fs))
                                if k==buttons["usual"]:
                                    assert trace[-1]==rows[i+h+1]["state"]
                            o=scoring_loss(trace)
                            o.update(gf=trace[-1]["score"][0]-s["score"][0],ga=trace[-1]["score"][1]-s["score"][1])
                            outcomes[k]=o
                        records.append(dict(seed=seed,tick=i,facts=f,features=field_vector(s,f),buttons=buttons,outcomes=outcomes))
                        env.set_state(snap)
                    obs=env.step(ids[row["action"]])[0][0]
                assert state(obs,12,fs)==game["final_state"]
            finally:
                env.close()
                db.close()
    save(OUT/stage/path.name.replace("match-","seed-"),dict(records=records))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        OUT.mkdir(exist_ok=True)
        dev=sorted((LEAGUE/"development/offside").glob("match-*.json"))+sorted(LATEST.glob("match-*.json"))
        test=sorted((LEAGUE/"confirmation/offside").glob("match-*.json"))
        assert len(dev)==44 and len(test)==40 and len({p.stem for p in dev+test})==84
        save(OUT/"design.json",dict(training=[p.stem for p in dev],test=[p.stem for p in test],horizon=HORIZON,
             method="All arms start from the same native snapshot at an exposed regain. Change one button then "
             "resume the same hosted player. Compare the recorded button, touching into space, running diagonally "
             "up the wing, a loft, and aiming or passing to a clear short outlet. Learn conditional values on 44 "
             "matches using goals scored minus twice goals conceded, with a 0.20 penalty for an ensuing box entry "
             "and 0.12 credit for a controlled exit. Retain ordinary play below a fixed 0.08 predicted advantage. "
             "On 40 other matches require fewer goals against, or fewer goals directly from losses, with neither "
             "increasing and at least 90% of baseline goals scored. Whole-game paired results govern promotion."))
        cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
        try:
            for stage,files in (("training",dev),("test",test)):
                rows=collect(files,stage,cache,OUT,__file__)
                print(stage,len(rows),flush=True)
        finally:
            cache.db.close()
