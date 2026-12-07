"""Isolate the newly selected defender's first button on the verified live rebound."""
from functools import lru_cache
from pathlib import Path
import json
import sqlite3
import sys
from branch_return_run import collect
from compare_dribble_pursuit import ROOT,CACHE
from defensive_contact_log import ContactLog
from evaluate_inkling import DecisionCache,simulator_slot
from match_store import load_match,save
from phase_controls import native_controls,keys_for,options
from protect_lead_pass import decide
from sampling_protocol import policy_id
from trace_native_concessions import OFFICIAL
from verify_parry_switch import OUT as PRIOR

OUT=PRIOR/"first-button"

def focus():
    data=json.loads((PRIOR/"result.json").read_text())["events"]
    cases=[r for r in data if r["event"]["best"]==r["outcomes"]["switch_once"]["active"][1] and
           r["outcomes"]["usual"]["active"][1]!=r["outcomes"]["switch_once"]["active"][1]]
    assert len(cases)==1
    return cases[0]

def engine(path,stage):
    logger=ContactLog()
    from football_loop import football,state
    case=focus();e=case["event"];g=load_match(path);rows=g["decisions"];i=e["tick"];fs=g["features"]
    keys=keys_for(*options(fs));aset,ids,_=native_controls(*options(fs))
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True);cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    @lru_cache(maxsize=4096)
    def ask(s,v):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,s),v)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        print(json.dumps([s,v]),flush=True);return json.loads(input())
    def pick(messages):return ask(messages[0]["content"],messages[1]["content"])
    with simulator_slot():
        env=football.create_environment(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],
            representation="raw",other_config_options=dict(action_set=aset,game_engine_random_seed=g["seed"],episode_number=g["seed"]%2,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for r in rows[:i]:raw=env.step(ids[r["action"]])[0][0]
            assert state(raw,12,fs)==rows[i]["state"]
            z=state(env.step(ids[keys["w"]])[0][0],12,fs)
            assert z["active"]==e["best"] and z["score"]==rows[i]["state"]["score"] and z["possession"][0]==-1
            prefix=rows[:i]+[dict(frame=i,state=rows[i]["state"],reply="w",action=keys["w"])]
            base=prefix+[dict(frame=i+1,state=z)]
            original=decide(dict(g,decisions=base),i+1,pick)
            assert original==case["outcomes"]["switch_once"]["buttons"][1]
            snap=env.get_state();out={}
            for k0 in keys:
                env.set_state(snap);hist=prefix.copy();s=z;own=None;next_shirts=[];actions=[];logger.start()
                for j in range(i+1,i+32):
                    hist.append(dict(frame=j,state=s))
                    k=k0 if j==i+1 else decide(dict(g,decisions=hist),j,pick)
                    hist[-1].update(action=keys[k],reply=k);logger.step(j)
                    s=state(env.step(ids[keys[k]])[0][0],12,fs);actions.append(k);next_shirts.append(s["active"])
                    if s["score"]!=z["score"]:break
                    if own is None and s["mode"]=="normal" and s["possession"][0]==0:own=j+1
                shots=logger.shots()
                out[k0]=dict(first_button=keys[k0],score=s["score"],regain_tick=own,ended=j+1,
                             first_actions=actions[:5],controlled_shirts=next_shirts[:5],opponent_shots=shots)
            expected=case["outcomes"]["switch_once"]
            assert out[original]["first_actions"]==expected["buttons"][1:6] and out[original]["score"][1]-z["score"][1]==expected["ga"]
        finally:env.close();db.close()
    save(OUT/stage/path.name.replace("match-","seed-"),dict(records=[dict(seed=g["seed"],switch_tick=i,
        before=e["active"],after=z["active"],score_before=z["score"],usual_button=original,outcomes=out)]))

def run():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True);case=focus();p=OFFICIAL/f"match-{case['event']['seed']}.json"
    db=DecisionCache(CACHE,"",(OFFICIAL/"sampler-checkpoint.txt").read_text().strip())
    try:rs=collect([p],"replay",db,OUT,__file__)
    finally:db.db.close()
    r=rs[0];initial=r["score_before"]
    prevented=[k for k,v in r["outcomes"].items() if v["score"][1]==initial[1]]
    save(OUT/"result.json",dict(prevented=prevented,**r));print("available buttons",len(r["outcomes"]),"prevented",prevented)

if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    else:run()
