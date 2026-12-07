"""Measure both legal recovery angles from the same native state with the frozen policy continuing."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json, sqlite3, sys
from audit_terminal_menus import OUT,PATHS,ROOT
from branch_return_run import collect
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache,simulator_slot
from match_store import load_match,save
from phase_controls import native_controls,options,keys_for
from player_context import messages_at
from retreat_choice import opening
from sampling_protocol import policy_id
from test_contested_clearance import SOURCE

WINDOW=110
def paths(group):
    split,level=group.split("-")
    if split=="reserve":
        folder=OUT.parent/"keeper-loft-target/confirmation"/level/"to_keeper"
        return sorted(folder.glob("match-*.json"))[:20]
    folder=PATHS[{"train":0,"tune":1,"extra":2}[split]][0]
    return sorted((OUT.parent/folder/level/"usual").glob("match-*.json"))

def engine(path,group):
    from football_loop import football,state
    g=load_match(path);fs=g["features"];rows=g["decisions"];seed=g["seed"]
    windows={}
    for i in range(len(rows)-WINDOW):
        if windows and i-next(reversed(windows))<WINDOW:continue
        if hit:=opening(g,i): windows[i]=hit
    settings=json.loads((path.parent/"settings.json").read_text())
    name,ids,_=native_controls(*options(fs));keys=keys_for(*options(fs))
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=4096)
    def choose(system,text):
        record=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if record:return json.loads(record[0])["key"]
        print(json.dumps([system,text]),flush=True);return json.loads(input())
    records=[]
    with simulator_slot():
        env=football.create_environment(env_name=settings["scenario"],representation="raw",
            other_config_options=dict(action_set=name,game_engine_random_seed=seed,episode_number=seed%2,
                render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for i,r in enumerate(rows):
                if i in windows:
                    diagonal,facts,obs=windows[i]
                    snap=env.get_state();initial=r["state"];assert state(raw,12,fs)==initial
                    outcomes={}
                    for action in ("4",diagonal):
                        observed=action==r["reply"]
                        history=rows[:i].copy();s=initial;env.set_state(snap)
                        regained=None;box=None;danger=None;streak=0;open_attack=True
                        for t in range(i,i+WINDOW):
                            if observed:k=rows[t]["reply"]
                            else:
                                history.append(dict(frame=t,state=s))
                                if t==i:k=action
                                else:
                                    a,b=messages_at(dict(g,decisions=history),t)
                                    k=choose(a["content"],b["content"])
                                history[-1].update(reply=k,action=keys[k])
                            s=state(env.step(ids[keys[k]])[0][0],12,fs)
                            if observed:assert s==rows[t+1]["state"]
                            if s["score"]!=initial["score"]:break
                            if open_attack:
                                if s["mode"]!="normal":open_attack=False;continue
                                streak=streak+1 if s["possession"][0]==0 else 0
                                if streak>=5:regained=t-i+1;open_attack=False
                                if s["possession"][0]==1:
                                    x,y=s["ball"][0]*54.4,abs(s["ball"][1]*83.6)
                                    if box is None and x<-37.9 and y<20.16:box=t-i+1
                                    if danger is None and x<-41 and y<11:danger=t-i+1
                        outcomes[action]=dict(ga=s["score"][1]-initial["score"][1],gf=s["score"][0]-initial["score"][0],
                               regained=regained,box=box,danger=danger)
                    records.append(dict(seed=seed,tick=i,diagonal=diagonal,actual=r["reply"],facts=facts,outcomes=outcomes))
                    env.set_state(snap)
                raw=env.step(ids[r["action"]])[0][0]
            assert state(raw,12,fs)==g["final_state"]
        finally:env.close();db.close()
    save(OUT/group/path.name.replace("match-","seed-"),dict(records=records))

def run(split):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    if not (OUT/"branch-design.json").exists():
        save(OUT/"branch-design.json",dict(horizon=WINDOW,sources={s+"/"+l:[str(p.relative_to(ROOT)) for p in paths(s+"-"+l)]
          for s in ("train","tune","extra","reserve") for l in ("medium","hard")},
          method="First straight-versus-diagonal retreat menu per defender/carrier, windows at least 110 ticks apart. Probe a single actual button from an identical native snapshot, then use the usual frozen hosted player. Baseline must reproduce every observed state. Fit on train; inspect tune; lock a rule before opening the reserve. Score actual goals first, then secure regains and denial of central box entries."))
    cache=DecisionCache(CACHE,"",(SOURCE/"sampler-checkpoint.txt").read_text().strip())
    try:
        for level in ("hard","medium"):
            group=split+"-"+level
            records=collect(paths(group),group,cache,OUT,__file__)
            save(OUT/(group+".json"),dict(records=records))
            print(group,len(records),flush=True)
    finally:cache.db.close()

if __name__=="__main__":
    if sys.argv[1]=="--engine":engine(Path(sys.argv[2]),sys.argv[3])
    else:run(sys.argv[1])
