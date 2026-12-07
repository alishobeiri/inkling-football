"""Replay the same forward passes and measure the actual effect of Inkling's first defensive route."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from math import dist
from pathlib import Path
import sqlite3
import subprocess
import sys

from audit_running_balls import OUT as PROJECT
from evaluate_inkling import DecisionCache,simulator_slot
from match_store import load_match,save
from phase_controls import keys_for,native_controls,options
from player_context import messages_at
from running_ball import ball_at,briefing,encode,launch,predictions
from opponent_receiver import weights
from sampling_protocol import policy_id
from tactical_context import xy
from test_restart_flight import ROOT,CACHE,SCENARIO
from test_transition_handoff import SOURCE

OUT=PROJECT/"same-pass-replays"
HORIZON=160


def engine(path,group):
    from football_loop import football,state
    g=load_match(path);rs=g["decisions"];cfg=g["features"]
    model=json.loads((PROJECT/"development/meet/features.json").read_text())["running_ball"]
    pols={m:dict(g,features=dict(cfg,running_ball=dict(model,approach=m))) for m in ("meet","screen")}
    cp=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=8192)
    def choose(sysmsg,obs):
        q=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,sysmsg),obs)).fetchone()
        if q:return json.loads(q[0])["key"]
        print(json.dumps([sysmsg,obs]),flush=True)
        return json.loads(input())
    starts={}
    previous=-1
    for i in range(1,len(rs)-HORIZON):
        opening=launch(rs,i)
        if opening is None or opening[0]==previous:continue
        menus={m:briefing(p,i) for m,p in pols.items()}
        if not any(menus.values()):continue
        previous=opening[0]
        s=rs[i]["state"];n=s["active"]
        x,ms=encode(s,i-opening[0],opening[1])
        pr,ts=predictions(x,ms,weights(model["path"],model["sha256"]))
        k=int(pr.argmax());t=float(ts[k]);point=ball_at(s,t)
        gap=dist(xy(s["ours"][n]),point)*54.4
        support=min(dist(xy(p),point)*54.4 for j,p in enumerate(s["ours"]) if j!=n and s["ours_active"][j])
        starts[i]=dict(launch=opening[0],raw=rs[i]["reply"],at=i,runner=k-11,eta=t,gap=gap,
                       support=support,goal_side=s["ours"][n][0]<=point[0],depth=(1+point[0])*54.4,
                       width=abs(point[1])*54.4,confidence=float(pr[k]),eligible=[m for m,v in menus.items() if v])
    name,indices,_=native_controls(*options(cfg));buttons={k:indices[v] for k,v in keys_for(*options(cfg)).items()}
    records=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=g["seed"],episode_number=g["seed"]%2,action_set=name,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for i,r in enumerate(rs):
                if i in starts:
                    st=state(raw,12,cfg);assert st==r["state"]
                    snap=env.get_state();case=starts[i];results={}
                    for m in ["original",*case["eligible"]]:
                        env.set_state(snap)
                        s=st;h=rs[max(0,i-90):i].copy();first=None;regain=None;control=None
                        box=False;continuing=True;changed=[]
                        for j in range(HORIZON):
                            tick=i+j
                            if m=="original":
                                key=rs[tick]["reply"]
                            else:
                                h.append(dict(frame=tick,state=s));idx=len(h)-1
                                # The intervention is available only during the original ball's flight.
                                anchor=launch(h,idx) if j<6 else None
                                targeted=anchor is not None and tick-idx+anchor[0]==case["launch"]
                                pol=pols[m] if targeted else g
                                sysmsg,ob=messages_at(dict(pol,decisions=h),idx)
                                key=choose(sysmsg["content"],ob["content"])
                                if targeted and sysmsg["content"]==model["system"]:
                                    changed.append(key)
                                h[-1].update(reply=key,action=keys_for(*options(cfg))[key])
                            if first is None:first=key
                            obs,_,done,_=env.step(buttons[key]);assert not done
                            s=state(obs[0],12,cfg)
                            if m=="original":assert s==rs[tick+1]["state"]
                            in_play=s["score"]==st["score"] and s["mode"]=="normal"
                            if control is None:
                                if not in_play:control="out"
                                elif s["possession"][0]!=-1:control="ours" if s["possession"][0]==0 else "theirs"
                            if s["possession"][0]==0 and regain is None and in_play:regain=j+1
                            if continuing:
                                if not in_play or regain is not None:continuing=False
                                elif s["possession"][0]==1 and s["ball"][0]<-.696 and abs(s["ball"][1])<.241:box=True
                        results[m]=dict(gf=s["score"][0]-st["score"][0],ga=s["score"][1]-st["score"][1],
                                        first=first,actions=changed,control=control,regain=regain,box=box)
                    env.set_state(snap);records.append(dict(**case,outcomes=results))
                raw=env.step(buttons[r["reply"]])[0][0]
            assert state(raw,12,cfg)==g["final_state"]
        finally:env.close()
    db.close()
    save(OUT/group/path.name.replace("match-","seed-"),dict(seed=g["seed"],records=records))


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    h=PROJECT.parent/"turnover-first-steps/held-sprint-handoff"
    wing=PROJECT.parent/"switch-of-play"
    groups=dict(train=[wing/"development/inside",wing/"confirmation/inside",h/"development/original"],
                test=[PROJECT/"confirmation/original",h/"target-distance/development/original"])
    save(OUT/"design.json",dict(groups={k:[str(f) for f in fs] for k,fs in groups.items()},horizon=HORIZON,
         method="First eligible observation per low opposing pass. Save the native state and play the original, "
         "intercept or goal-side prompts while the original ball remains loose. The exact same hosted policy plays "
         "every other decision. Allow goals by either side over 16 seconds. Compare first touch and box entry."))
    cache=DecisionCache(CACHE,"",(SOURCE/"sampler-checkpoint.txt").read_text().strip())
    def collect(p,group):
        if (OUT/group/p.name.replace("match-","seed-")).is_file():return
        with subprocess.Popen([str(ROOT/".football/bin/python"),"-u",__file__,"--engine",str(p),group],cwd=ROOT,
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
            for l in proc.stdout:
                sysmsg,obs=json.loads(l)
                proc.stdin.write(json.dumps(cache.choose(obs,sysmsg))+"\n");proc.stdin.flush()
            if proc.wait():raise RuntimeError(p)
    seen=set()
    try:
        for group,folders in groups.items():
            (OUT/group).mkdir(exist_ok=True)
            paths=[p for f in folders for p in sorted(f.glob("match-*.json"))]
            assert len(seen|{p.name for p in paths})==len(seen)+len(paths)
            seen.update(p.name for p in paths)
            with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(lambda p:collect(p,group),paths))
            cases=[c for p in (OUT/group).glob("seed-*.json") for c in json.loads(p.read_text())["records"]]
            report={}
            for m in ("original","meet","screen"):
                sums=Counter()
                for c in cases:
                    o=c["outcomes"].get(m,c["outcomes"]["original"])
                    sums.update(cases=1,goals_for=o["gf"],goals_against=o["ga"],our_first_touch=o["control"]=="ours",box=o["box"])
                report[m]=sums
            save(OUT/f"{group}.json",report)
            print(group,report,flush=True)
    finally:cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    else:main()
