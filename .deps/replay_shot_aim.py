"""Fork the same genuine shot before and after the request to test placement and release timing."""
from collections import Counter
from functools import lru_cache
import json
from math import dist,hypot
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audit_hard_final_pass import HARD,NEW
from branch_return_run import collect
from diagnose_frozen_difficulty import CACHE,MEDIUM
from evaluate_inkling import DecisionCache,simulator_slot
from finishing_angle import placement
from match_store import load_match,save
from outlet_windup import windup
from passing_targets import held_key
from phase_controls import keys_for,native_controls,options
from player_context import messages_at
from sampling_protocol import policy_id
from tactical_context import xy

OUT=ROOT/"runs/hard-development/shot-aim"
MODES=("usual","release","after","before")
SPAN=50

def openings(g):
    rows=g["decisions"]
    result={}
    last=-SPAN
    for i,r in enumerate(rows[:-SPAN]):
        s=r["state"]
        n=s["active"]
        if (r["reply"]!="s" or i-last<SPAN or not n or s["mode"]!="normal" or s["possession"]!=[0,n]
                or not .43<s["ball"][0]<.95 or abs(s["ball"][1])*83.6>24):
            continue
        pending=False
        for old in reversed(rows[max(0,i-8):i]):
            z=old["state"]
            if z["mode"]!="normal" or z["active"]!=n or z["possession"]!=[0,n] or z["score"]!=s["score"]:
                break
            if old["reply"] in ("s","p","l","h"):
                pending=True
                break
        if pending:continue
        aim=placement(s)
        if aim is None or aim[0]==held_key(s) or (aim[1]-aim[2])*54.4 < .55:continue
        result[i]=dict(aim=aim[0],held=held_key(s),gap_gain=round((aim[1]-aim[2])*54.4,2),shirt=n,
                       depth=round((1-s["ball"][0])*54.4,2))
        last=i
    return result

def scripted(mode,j,f,states):
    if mode=="usual":return None
    if j==0:return f["aim"] if mode=="before" else "s"
    if j>7 or not windup(states,f["shirt"]):return None
    if mode=="before" and j==1:return "s"
    if mode=="release":return "5"
    return f["aim"]

def engine(path,group):
    from football_loop import football,state
    g=load_match(path);rs=g["decisions"];fs=g["features"];seed=g["seed"]
    scenario=json.loads((path.parent/"settings.json").read_text())["scenario"]
    assert scenario=="11_vs_11_hard_stochastic"
    starts=openings(g);cases=[]
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    assert cp==(MEDIUM/"sampler-checkpoint.txt").read_text().strip()
    name,ids,_=native_controls(*options(fs));keys=keys_for(*options(fs))
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=4096)
    def choose(a,b):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,a),b)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        print(json.dumps([a,b]),flush=True)
        return json.loads(input())
    with simulator_slot():
        env=football.create_environment(env_name=scenario,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set=name,render_resolution_x=960,render_resolution_y=540))
        try:
            obs=env.reset()[0]
            for i,r in enumerate(rs):
                if i in starts:
                    start=r["state"]
                    assert state(obs,12,fs)==start
                    snap=env.get_state();outcomes={}
                    for m in MODES:
                        env.set_state(snap);states=[start];hist=rs[:i].copy()
                        launch=None;on_frame=None;direct=False;unbroken=True
                        for j in range(SPAN):
                            now=states[-1]
                            if m=="usual":k=rs[i+j]["reply"]
                            else:
                                hist.append(dict(state=now,frame=i+j))
                                k=scripted(m,j,starts[i],states)
                                if k is None:
                                    a,b=messages_at(dict(g,decisions=hist),len(hist)-1)
                                    k=choose(a["content"],b["content"])
                                hist[-1].update(reply=k,action=keys[k])
                            ob,_,done,_=env.step(ids[keys[k]]);assert not done
                            s=state(ob[0],12,fs);states.append(s)
                            if m=="usual":assert s==rs[i+j+1]["state"]
                            if unbroken:
                                if s["score"][0]>start["score"][0]:
                                    direct=True
                                if s["mode"]!="normal" or s["possession"][0]==1 or (s["possession"][0]==0 and
                                        (s["possession"][1]!=starts[i]["shirt"] or launch)):
                                    unbroken=False
                                v=xy(s["ball_direction"])
                                if launch is None and v[0]>.022 and dist(v,xy(now["ball_direction"]))*54.4>.72:
                                    x,y=xy(s["ball"]);y_line=54.4*(y+(1-x)*v[1]/v[0])
                                    launch=dict(delay=j+1,x=round(x,4),y=round(y,4),vx=round(v[0],4),vy=round(v[1],4),
                                                crossing=round(y_line,2))
                                    on_frame=abs(y_line)<3.7
                        outcomes[m]=dict(gf=s["score"][0]-start["score"][0],ga=s["score"][1]-start["score"][1],
                                         direct_goal=direct,launch=launch,on_frame=on_frame)
                    cases.append(dict(seed=seed,tick=i,**starts[i],outcomes=outcomes))
                    env.set_state(snap)
                obs=env.step(ids[r["action"]])[0][0]
            assert state(obs,12,fs)==g["final_state"]
        finally:
            env.close()
            db.close()
    save(OUT/group/path.name.replace("match-","seed-"),dict(records=cases))

def run():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True,parents=True)
    dirs=(HARD,NEW/"hard/usual")
    sets=[sorted(d.glob("match-*.json")) for d in dirs]
    assert len(sets[0])==len(sets[1])==20 and set(p.name for p in sets[0]).isdisjoint(p.name for p in sets[1])
    save(OUT/"design.json",dict(seeds=[[p.name for p in files] for files in sets],horizon=SPAN,
        method="All fresh shot requests at 0.43 < x < 0.95 with predicted keeper clearance improved by at least 0.55 m and projected aim different from the held heading. Compare exact ordinary continuation, shoot then release, shoot then steer, and steer for one tick then shoot. Keep the start state and simulated clock identical. Return to Inkling after release or at 0.8 s. Count both direct goals and goals within five seconds. These scripted button sequences are diagnostic branches. Advance a placement to a hosted trial only if it beats usual in goals, achieves at least as many direct goals, matches or beats release in goals and allows no additional goals in each seed set."))
    cache=DecisionCache(CACHE,"",(MEDIUM/"sampler-checkpoint.txt").read_text().strip())
    eligible=set(MODES[2:])
    try:
        for group,files in zip(("initial","reserved"),sets):
            if not eligible:break
            cases=collect(files,group,cache,OUT,__file__)
            totals={}
            for m in MODES:
                c=Counter()
                for e in cases:
                    z=e["outcomes"][m];base=e["outcomes"]["usual"];rel=e["outcomes"]["release"]
                    c.update(n=1,gf=z["gf"],ga=z["ga"],direct=z["direct_goal"],launched=z["launch"] is not None,
                             projected_on_goal=z["on_frame"] is True,net_new=z["gf"]-base["gf"],
                             shot_changed_from_release=z["launch"]!=rel["launch"])
                totals[m]=c
            u=totals["usual"];rel=totals["release"]
            eligible={m for m in eligible if totals[m]["gf"]>u["gf"] and totals[m]["direct"]>=u["direct"] and
                      totals[m]["gf"]>=rel["gf"] and totals[m]["ga"]<=u["ga"]}
            save(OUT/(group+".json"),dict(totals=totals,eligible=sorted(eligible),records=cases))
            print(group,totals,sorted(eligible),flush=True)
        save(OUT/"decision.json",dict(completed=group,eligible=sorted(eligible)))
    finally:cache.db.close()

if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    else:run()
