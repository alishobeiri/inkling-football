"""Fork actual redirected support turns and compare immediate delivery with finishing the turn."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from math import dist
import json,sqlite3,sys
from branch_return_run import collect
from compare_dribble_pursuit import ROOT,CACHE
from evaluate_inkling import DecisionCache,simulator_slot
from label_offside_attempts import OUT as RISKS
from match_store import load_match,save
from offside_attempt import SYSTEM
from pass_review import decide
from phase_controls import native_controls,options,keys_for
from reviewed_delivery import checked_route,continuation as immediate
from sampling_protocol import policy_id
from settled_delivery import continuation as settled
from tactical_context import xy

OUT=RISKS/"settled-turn"
def engine(path,level):
    from football_loop import football,state
    g=load_match(path);rows,fs,seed=g["decisions"],g["features"],g["seed"]
    points={}
    for i,r in enumerate(rows[:-111]):
        if r.get("proposed_reply") and r.get("reply")!="p" and (plan:=checked_route(g,i)):
            points[i+1]=plan
    name,ids,_=native_controls(*options(fs));keys=keys_for(*options(fs))
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=2048)
    def choose(system,text):
        record=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if record:return json.loads(record[0])["key"]
        print(json.dumps([system,text]),flush=True);return json.loads(input())
    def sample(pair):return choose(pair[0]["content"],pair[1]["content"])
    records=[]
    with simulator_slot():
        env=football.create_environment(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],representation="raw",other_config_options=dict(action_set=name,game_engine_random_seed=seed,episode_number=seed%2,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0];native=env.unwrapped._env._env
            for i,r in enumerate(rows):
                if i in points:
                    snap=env.get_state();before=r["state"];n=rows[i-1]["state"]["active"];who=points[i][1]
                    assert before==state(raw,12,fs);out={}
                    for mode in ("usual","immediate","settled"):
                        env.set_state(snap);hist=rows[:i].copy();z=before;rec=None;ended=False;last=0;offside=False
                        for j in range(i,i+100):
                            if mode=="usual":k=rows[j]["reply"]
                            else:
                                hist.append(dict(frame=j,state=z));game=dict(g,decisions=hist)
                                cue=(immediate if mode=="immediate" else settled)(game,j) if j-i<18 else None
                                k=choose(SYSTEM,cue[0]) if cue else decide(game,j,sample)
                                hist[-1].update(reply=k,action=keys[k])
                            prev=env.get_state() if not ended else None
                            z=state(env.step(ids[keys[k]])[0][0],12,fs)
                            if mode=="usual":assert z==rows[j+1]["state"]
                            if z["score"]!=before["score"]:break
                            if ended:continue
                            if z["mode"]!="normal":
                                if z["mode"]=="free_kick":
                                    env.set_state(prev);native.config.offsides=False
                                    try:plain=env.step(ids[keys[k]])[0][0]
                                    finally:native.config.offsides=True;env.set_state(prev)
                                    assert z==state(env.step(ids[keys[k]])[0][0],12,fs)
                                    if int(plain["game_mode"])==0:
                                        b=xy(z["ball"]);d=[min(dist(xy(p),b) for p,a in zip(z[t],z[t+"_active"]) if a) for t in ("ours","theirs")]
                                        offside=d[1]<d[0]
                                ended=True;continue
                            side,owner=z["possession"]
                            if side==1:ended=True
                            if side==0:
                                last=j+1-i
                                if rec is None and owner!=n:rec=owner
                        out[mode]=dict(named=rec==who,received=rec is not None,retained_ticks=last,offside=offside,
                                       gf=z["score"][0]-before["score"][0],ga=z["score"][1]-before["score"][1])
                    records.append(dict(seed=seed,tick=i,receiver=who,outcomes=out));env.set_state(snap)
                raw=env.step(ids[r["action"]])[0][0]
            assert state(raw,12,fs)==g["final_state"]
        finally:env.close();db.close()
    save(OUT/level/path.name.replace("match-","seed-"),dict(records=records))

def run():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    save(OUT/"design.json",dict(method="Start after all observed support turns by the post-choice player on the 30 existing paired fixtures. Compare ordinary play, immediate pass and held aim, or short delay until body movement aligns while space permits. Native referee active. Require a longer mean possession with no increase in offsides or goals against and no loss of scoring compared with immediate delivery before full matches."))
    root=RISKS/"after-choice/development";cache=DecisionCache(CACHE,"",(root/"hard/guard/sampler-checkpoint.txt").read_text().strip())
    try:
        totals={}
        for level in ("medium","hard"):
            rows=collect(sorted((root/level/"guard").glob("match-*.json")),level,cache,OUT,__file__)
            totals[level]={m:dict(Counter({k:sum(r["outcomes"][m][k] for r in rows) for k in ("named","received","retained_ticks","offside","gf","ga")}),positions=len(rows)) for m in ("usual","immediate","settled")}
            print(level,totals[level],flush=True)
        save(OUT/"results.json",totals)
    finally:cache.db.close()
if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    else:run()
