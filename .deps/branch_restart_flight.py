"""Replay each relevant long free kick under all three hosted contexts from the same native state."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import json
import sqlite3
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluate_inkling import DecisionCache,SCENARIO,simulator_slot
from match_store import load_match,save
from phase_controls import native_controls,options,keys_for
from restart_flight import briefing,launch
from player_context import messages_at
from sampling_protocol import policy_id
from test_restart_flight import SOURCE,CACHE,OUT as PROJECT,config
from test_central_break import OUT as CENTRAL
from test_turnover_duels import DEST as DUEL

OUT=PROJECT/"paired-restarts"
MODES=("usual","meet","screen")

def engine(group,path):
    from football_loop import football,state
    g=load_match(path);seed=g["seed"];rows=g["decisions"]
    games={m:dict(g,features=config(m)) for m in MODES}
    cp=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=5000)
    def button(system,text):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if hit is not None:return json.loads(hit[0])["key"]
        print(json.dumps([system,text]),flush=True);return json.loads(input())
    starts={};seen=set()
    for i,r in enumerate(rows[:-45]):
        j=launch(rows,i)
        if j is None or j in seen:continue
        if any(briefing(games[m],i) for m in MODES[1:]):
            starts[i]=j;seen.add(j)
    names,idx,_=native_controls(*options(g["features"]));keys={k:idx[v] for k,v in keys_for(*options(g["features"])).items()}
    events=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
        try:
            obs=env.reset()[0]
            for t,r in enumerate(rows):
                if t in starts:
                    snap=env.get_state();first=state(obs,12,g["features"]);assert first==r["state"]
                    outcomes={};horizon=min(120,3000-t)
                    for m,pol in games.items():
                        env.set_state(snap);s=first;h=rows[max(0,t-42):t];actions=[];duel=None;original_attack=True
                        goal=False;menu=0;regain=None;box=False;first_shirt=None
                        for step in range(horizon):
                            pol["decisions"]=h+[dict(frame=t+step,state=s)]
                            a,b=messages_at(pol,len(h));k=button(a["content"],b["content"]);actions.append(k)
                            if m=="usual":assert k==rows[t+step]["reply"]
                            if m!="usual":menu+=a["content"]==pol["features"]["restart_flight"]["system"]
                            h=(h+[dict(state=s,frame=t+step,reply=k)])[-42:]
                            raw,_,done,_=env.step(keys[k]);assert not done
                            ns=state(raw[0],12,g["features"])
                            if m=="usual":assert ns==rows[t+step+1]["state"]
                            if original_attack:
                                if ns["score"][1]>first["score"][1]:goal=True
                                if ns["possession"][0]==1 and ns["ball"][0]*54.4 < -37.9 and abs(ns["ball"][1]*83.6)<20.2:box=True
                                if duel is None and ns["possession"][0]!=-1:
                                    duel=ns["possession"][0];first_shirt=ns["possession"][1]
                                if ns["possession"][0]==0:regain=step+1
                                if regain or ns["score"]!=first["score"] or ns["mode"]!="normal":original_attack=False
                            s=ns
                        outcomes[m]=dict(gf=s["score"][0]-first["score"][0],ga=s["score"][1]-first["score"][1],
                          goal_before_regain=goal,box_before_regain=box,first_owner=duel,first_shirt=first_shirt,regain=regain,options=menu,buttons="".join(actions))
                    env.set_state(snap)
                    events.append(dict(tick=t,restart=starts[t],outcomes=outcomes))
                obs=env.step(idx[r["action"]])[0][0]
            assert list(map(int,obs["score"]))==g["score"]
        finally:env.close();db.close()
    save(OUT/group/f"seed-{seed}.json",dict(seed=seed,events=events))

def run(group,path,cache):
    if (OUT/group/path.name.replace("match-","seed-")).is_file():return
    with subprocess.Popen([str(ROOT/".football/bin/python"),"-u",__file__,"--engine",group,str(path)],cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as p:
        for line in p.stdout:
            s,t=json.loads(line);p.stdin.write(json.dumps(cache.choose(t,s))+"\n");p.stdin.flush()
        if p.wait():raise RuntimeError(path)

def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    groups={"development":sorted(SOURCE.glob("match-*.json"))+sorted((CENTRAL/"confirmation/usual").glob("match-*.json")),
            "reserved":sorted((DUEL/"confirmation/usual").glob("match-*.json"))}
    cache=DecisionCache(CACHE,"",(SOURCE/"sampler-checkpoint.txt").read_text().strip())
    try:
        for group,paths in groups.items():
            (OUT/group).mkdir(exist_ok=True)
            with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(lambda p:run(group,p,cache),paths))
            events=[dict(seed=e["seed"],**c) for p in (OUT/group).glob("seed-*.json") for e in [json.loads(p.read_text())] for c in e["events"]]
            tallies={}
            for m in MODES:
                n=Counter()
                for c in events:
                    o=c["outcomes"][m]
                    n.update(events=1,goals_from_restart=int(o["goal_before_regain"]),box=int(o["box_before_regain"]),our_first_touch=int(o["first_owner"]==0),
                             gf=o["gf"],ga=o["ga"],fewer_goals_than_original=int(o["ga"]<c["outcomes"]["usual"]["ga"]),
                             more_goals_than_original=int(o["ga"]>c["outcomes"]["usual"]["ga"]))
                tallies[m]=n
            save(OUT/f"{group}.json",dict(matches=len(paths),methods=tallies));print(group,tallies,flush=True)
    finally:cache.db.close()

if __name__=="__main__":
    if "--engine" in sys.argv:engine(sys.argv[2],Path(sys.argv[3]))
    else:main()
