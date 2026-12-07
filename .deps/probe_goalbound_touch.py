"""Measure when an outfielder can still affect the recorded goalbound free kick."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from concession_risk import messages as frozen
from evaluate_inkling import SCENARIO
from football_loop import football,state
from match_store import load_match,save
from player_context import ACTION_KEYS
from test_clearance_heading import OUT,CONTROLS
from test_concession_briefings import briefing


def run():
    g=load_match(CONTROLS[0]/"match-7369.json");rows=g["decisions"]
    cfg,table=briefing("players-top20")
    env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
        "game_engine_random_seed":7369,"episode_number":1,"action_set":"default","render_resolution_x":960,"render_resolution_y":540})
    records=[]
    try:
        raw=env.reset()[0]
        for t in range(2581):
            s=state(raw,12,cfg["features"]);r=rows[t]
            assert s==r["state"]
            if t in (2555,2561,2565,2568,2571,2574,2576,2578,2579,2580):
                snap=env.get_state();out={}
                for key in ("usual","3","9","6","2","8","x","5","h","s","p","t"):
                    for duration in ((1,) if key=="usual" else (1,5)):
                        env.set_state(snap);now=s;h=rows[t-4:t];first_regain=None
                        for j in range(65):
                            cfg["decisions"]=h+[dict(state=now)]
                            msg=frozen(cfg,len(h))
                            k=table[msg[0]["content"]][msg[1]["content"]]
                            if j<duration and key!="usual" and now["mode"]=="normal" and now["active"]==s["active"]:k=key
                            h=(h+[dict(state=now,reply=k)])[-4:]
                            batch,_,done,_=env.step(ACTION_KEYS.index(k));assert not done
                            now=state(batch[0],12,cfg["features"])
                            if key=="usual":assert now==rows[t+j+1]["state"]
                            if now["possession"][0]==0 and first_regain is None:first_regain=j+1
                        out[f"{key}/{duration}"]=dict(score=now["score"],regain=first_regain)
                records.append(dict(tick=t,active=s["active"],possession=s["possession"],ball=s["ball"],outcomes=out))
                env.set_state(snap)
            raw=env.step(ACTION_KEYS.index(r["reply"]))[0][0]
    finally:env.close()
    save(OUT/"goalbound-timing.json",records)
    for r in records:
        print(r["tick"],[k for k,v in r["outcomes"].items() if v["score"][1]==0],flush=True)


if __name__=="__main__":run()
