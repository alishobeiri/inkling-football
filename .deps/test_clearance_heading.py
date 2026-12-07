"""Replay the backwards clearance and compare heading information on paired medium fixtures."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from clearance_heading import GUIDE,KICKS,messages,text
from evaluate_inkling import DecisionCache,SCENARIO
from match_analysis import score_totals
from match_store import load_match,save
from player_context import system_prompt
from sampling_protocol import policy_id

RISK=ROOT/"runs/tinker-imitation/concession-risk";SOURCE=RISK/"frozen";OUT=RISK/"clearance-heading"
CACHE=ROOT/"runs/reliability/v03/hosted-actions.sqlite"
CONTROLS=[RISK/"midfield-screen/development/usual",RISK/"midfield-screen/switch-series-matches/forecast-validation/usual"]
CONFIGS={"posts":(3.7,18),"goalmouth":(7.5,23)}
DEV=[*range(7351,7371),*range(7601,7621)]
CONFIRM=list(range(8201,8241))
BOUNCE="--bounce" in sys.argv
INCOMING="--incoming" in sys.argv or BOUNCE
FEATURE="rebound_touch" if BOUNCE else "goalbound_reception" if INCOMING else "clearance_heading"
if INCOMING:
    import goalbound_reception as early
    OUT=RISK/"goalbound-reception";CONFIGS={"at-feet":(18,2.8,1.4),"dropping":(24,4.5,2.2)}
    CONFIRM=list(range(8241,8281))
if BOUNCE:
    import rebound_touch as early
    OUT=RISK/"rebound-touch";CONFIGS={"landing":(20,3.2,1.4),"apex":(20,3.2,1.4)}
    CONFIRM=list(range(8321,8361))


def config(mode):
    fs=json.loads((SOURCE/"features.json").read_text())
    if mode!="usual":
        if INCOMING:
            depth,reach,height=CONFIGS[mode]
            fs[FEATURE]=dict(depth=depth,reach=reach,height=height,system=system_prompt(12,SCENARIO,1,early.GUIDE))
            if BOUNCE:fs[FEATURE]["phase"]=mode
        else:
            width,depth=CONFIGS[mode]
            fs[FEATURE]=dict(width=width,depth=depth,system=system_prompt(12,SCENARIO,1,GUIDE))
    return fs


def warm():
    system=config(next(iter(CONFIGS)))[FEATURE]["system"]
    cp=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
    prompts=([early.text(*case) for case in product(("landing","apex") if BOUNCE else ("air","ground"),("9","3"))] if INCOMING else
             [text(*case) for case in product(("motion","heading"),("9","3"),KICKS)])
    cache=DecisionCache(CACHE,system,cp)
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            replies=dict(zip(prompts,pool.map(cache.choose,prompts),strict=True))
        save(OUT/"sampled.json",dict(system=system,policy=policy_id(cp,system),replies=replies))
    finally:cache.db.close()


def replay():
    from concession_risk import messages as frozen
    from football_loop import football,state
    from player_context import ACTION_KEYS
    from test_concession_briefings import briefing
    seed=7369;game=load_match(CONTROLS[0]/f"match-{seed}.json");rows=game["decisions"];out={}
    src,tables=briefing("players-top20");table=json.loads((OUT/"sampled.json").read_text())
    assert table["policy"]==policy_id((SOURCE/"sampler-checkpoint.txt").read_text().strip(),table["system"])
    tables[table["system"]]=table["replies"];start,end=(2555 if INCOMING else 2579),2710
    env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
        "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default","render_resolution_x":960,"render_resolution_y":540})
    try:
        raw=env.reset()[0]
        for t in range(start):raw=env.step(ACTION_KEYS.index(rows[t]["reply"]))[0][0]
        snap=env.get_state()
        for mode in ("usual",*CONFIGS):
            cfg=config(mode);env.set_state(snap);raw=env.unwrapped.observation()[0]
            assert state(raw,12,cfg)==rows[start]["state"]
            h=rows[start-12:start];chosen=[];trace=[];curgame=dict(view=12,features=cfg,system_prompt=src["system_prompt"])
            for t in range(start,end):
                s=state(raw,12,cfg);curgame["decisions"]=h+[dict(state=s,frame=t)]
                emit=early.messages if INCOMING else messages
                msg=emit(curgame,len(h)) if mode!="usual" else None
                msg=msg or frozen(curgame,len(h));k=tables[msg[0]["content"]][msg[1]["content"]]
                if msg[0]["content"]==table["system"]:chosen.append([t,k])
                if mode=="usual":assert s==rows[t]["state"] and k==rows[t]["reply"]
                if t<2591:trace.append(dict(tick=t,ball=s["ball"],score=s["score"],possession=s["possession"],reply=k))
                h=(h+[dict(state=s,reply=k,frame=t)])[-12:]
                raw=env.step(ACTION_KEYS.index(k))[0][0]
            out[mode]=dict(start_score=rows[start]["state"]["score"],end_score=list(map(int,raw["score"])),chosen=chosen,trace=trace)
    finally:env.close()
    save(OUT/"recorded-clearance.json",out)


def matches(stage,mode,seeds):
    folder=OUT/stage/mode
    if stage!="development" or mode!="usual":
        folder.mkdir(parents=True,exist_ok=True)
        for name in ("tactics.txt","sampler-checkpoint.txt"):shutil.copyfile(SOURCE/name,folder/name)
        save(folder/"features.json",config(mode))
        subprocess.run([str(ROOT/".training/bin/python"),"-u","evaluate_inkling.py",str(folder),"--view","12",
                        "--interval","1","--difficulty","medium","--checkpoint",str(folder/"sampler-checkpoint.txt"),
                        "--cache",str(CACHE),"--seeds",*map(str,seeds)],cwd=ROOT,check=True)
    scores=[];count=Counter()
    for seed in seeds:
        d=(CONTROLS[0] if seed<7600 else CONTROLS[1]) if mode=="usual" and stage=="development" else folder
        g=load_match(d/f"match-{seed}.json")
        assert g["finished"] and g["seed"]==seed and g["frames"]==len(g["decisions"])==3001
        scores.append(g["score"])
        if mode!="usual":
            cfg=g["features"][FEATURE]
            for i,r in enumerate(g["decisions"]):
                q=(early.messages if INCOMING else messages)(g,i)
                if q and q[0]["content"]==cfg["system"]:count[r["reply"]]+=1
    return dict(**score_totals(scores),scores=scores,interventions=dict(count))


def main(replaying=False):
    OUT.mkdir(exist_ok=True,parents=True)
    if replaying:replay();return
    save(OUT/"design.json",dict(development=DEV,confirmation=CONFIRM,diagnosed_seed=7369,
        thresholds=CONFIGS,feature=FEATURE,test=("Intervene while the closest outfielder and an incoming loose ball are running toward our goalmouth, before possession." if INCOMING else "Intervene before a proposed kick while the outfielder owns the ball deep in our half and an observed trajectory intersects the goalmouth.")+
        " Use hosted single-token choices and the ordinary actor elsewhere. Verify the same-state replay; rank by clean wins, then goals allowed and scored, then wins. Advance only with an improvement, no additional concessions and at most one win lost."))
    warm()
    flag=["--bounce"] if BOUNCE else ["--incoming"] if INCOMING else []
    subprocess.run([str(ROOT/".football/bin/python"),"-u",__file__,"--replay",*flag],check=True,cwd=ROOT)
    modes=["usual",*CONFIGS]
    for stage,seeds in (("development",DEV),("confirmation",CONFIRM)):
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            futures={m:pool.submit(matches,stage,m,seeds) for m in modes}
            results={m:f.result() for m,f in futures.items()}
        save(OUT/f"{stage}.json",results);ref=results["usual"]
        def rank(m):
            r=results[m];return r["clean_wins"],-r["goals_against"],r["goals_for"],r["wins"]
        print(stage,{m:(r["wins"],r["clean_wins"],r["goals_for"],r["goals_against"]) for m,r in results.items()},flush=True)
        best=max(modes[1:],key=rank)
        if rank(best)<=rank("usual") or results[best]["goals_against"]>ref["goals_against"] or results[best]["wins"]<ref["wins"]-1:break
        modes=["usual",best]


if __name__=="__main__":main("--replay" in sys.argv)
