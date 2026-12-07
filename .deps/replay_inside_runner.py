"""Replay the nine reviewed goals and ordinary wing attacks with the actual hosted options."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audit_inside_receptions import scan
from evaluate_inkling import DecisionCache,SCENARIO,simulator_slot
from match_store import load_match,save
from player_context import ACTION_KEYS,messages_at,system_prompt
from test_clearance_heading import CACHE,SOURCE

REVIEW=ROOT/"runs/staged-reliability/medium/20261202T034851435247Z"
OUT=SOURCE.parent/"inside-runner/replays"
MODES=("usual","flight","read","track","line")


def configurations():
    import inside_runner,winger_cover
    initial=json.loads((SOURCE/"features.json").read_text())
    old=json.loads((ROOT/"runs/tinker-imitation/opponent-pass-forecast/model.json").read_text())
    early=json.loads((OUT.parent/"forecast/model.json").read_text())
    return dict(usual=initial,**{key:dict(initial,inside_runner=dict(**old,phase=key,system=system_prompt(12,SCENARIO,1,inside_runner.GUIDE)))
                                for key in ("flight","read")},
                **{key:dict(initial,winger_cover=dict(**early,mode=key,system=system_prompt(12,SCENARIO,1,winger_cover.GUIDE)))
                   for key in ("track","line")})


def engine(seed):
    from football_loop import football,state
    from test_concession_briefings import briefing
    path=OUT/f"seed-{seed}.json"
    if path.exists():return
    g=load_match(REVIEW/f"match-{seed}.json");rows=g["decisions"]
    goal_events,passes=scan(g,seed)
    cases={}
    for event in goal_events:
        end=event["tick"]
        cases[("reviewed goal",end)]=(max(0,end-120),min(3001,end+40))
    pool=[p for p in passes if p["release"]>=30 and p["release"]+120<3001]
    for p in random.Random(seed+3371).sample(pool,min(2,len(pool))):
        j=p["release"];cases[("sampled pass",j)]=(j-30,j+120)
    base,answers=briefing("players-top20");features=configurations()
    cp=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set="default",render_resolution_x=960,render_resolution_y=540))
        try:
            obs=env.reset()[0];snapshots={};starts={v[0] for v in cases.values()}
            for t in range(max(starts,default=-1)+1):
                assert state(obs,12,features["usual"])==rows[t]["state"]
                if t in starts:snapshots[t]=env.get_state()
                obs=env.step(ACTION_KEYS.index(rows[t]["reply"]))[0][0]
            all_results=[]
            for (group,anchor),(first,last) in cases.items():
                results={}
                for mode in MODES:
                    game=dict(base,features=features[mode]);hist=rows[max(0,first-12):first]
                    env.set_state(snapshots[first]);raw=env.unwrapped.observation()[0]
                    start=state(raw,12,features[mode]);assert start==rows[first]["state"]
                    actions=[];alternatives=0
                    for t in range(first,last):
                        s=state(raw,12,features[mode]);game["decisions"]=hist+[dict(state=s,frame=t)]
                        if mode=="usual":assert s==rows[t]["state"]
                        sysmsg,q=messages_at(game,len(hist));system=sysmsg["content"];text=q["content"]
                        if system not in answers:answers[system]={}
                        if text not in answers[system]:
                            print(json.dumps([system,text]),flush=True)
                            response=sys.stdin.readline()
                            if not response:raise EOFError("Hosted player did not return a choice")
                            answers[system][text]=json.loads(response)
                        k=answers[system][text]
                        if mode=="usual":assert k==rows[t]["reply"]
                        if system!=base["system_prompt"] and (mode!="usual" and system==features[mode].get("inside_runner",features[mode].get("winger_cover",{})).get("system")):
                            normal=text.split(" | ")[-1][0]
                            actions.append([t,k,normal]);alternatives+=k!=normal
                        hist=(hist+[dict(state=s,frame=t,reply=k)])[-12:]
                        raw=env.step(ACTION_KEYS.index(k))[0][0]
                    final=list(map(int,raw["score"]))
                    if mode=="usual":assert final==(rows[last]["state"] if last<len(rows) else g["final_state"])["score"]
                    results[mode]=dict(changed=alternatives,actions=actions,score=final,
                        ga=final[1]-start["score"][1],gf=final[0]-start["score"][0])
                all_results.append(dict(kind=group,anchor=anchor,start=first,end=last,results=results))
            save(path,dict(seed=seed,checkpoint=cp,cases=all_results))
        finally:env.close()


def service(seed,cache):
    with subprocess.Popen([str(ROOT/".football/bin/python"),"-u",__file__,"--engine",str(seed)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1) as proc:
        try:
            for line in proc.stdout:
                system,text=json.loads(line)
                proc.stdin.write(json.dumps(cache.choose(text,system))+"\n");proc.stdin.flush()
            if proc.wait():raise RuntimeError(f"Replay worker failed for {seed}")
        finally:
            if proc.poll() is None:proc.terminate()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(int(sys.argv[2]));sys.exit()
    OUT.mkdir(exist_ok=True,parents=True)
    seeds=json.loads((REVIEW/"frozen.json").read_text())["seeds"]
    save(OUT/"design.json",dict(seeds=seeds,variants=MODES,
         review="Restore the same game 12 seconds before each of the nine goals, play through four seconds beyond it. Also sample up to two actual inward passes per fixture regardless of outcome and play three seconds before release through twelve seconds after release. These are diagnostic windows only."))
    cache=DecisionCache(CACHE,"",(SOURCE/"sampler-checkpoint.txt").read_text().strip())
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(lambda s:service(s,cache),seeds))
    finally:cache.db.close()
    totals={group:{k:Counter() for k in MODES} for group in ("reviewed goal","sampled pass")}
    for seed in seeds:
        for row in json.loads((OUT/f"seed-{seed}.json").read_text())["cases"]:
            usual=row["results"]["usual"]["ga"]
            for k,res in row["results"].items():
                c=totals[row["kind"]][k]
                c.update(windows=1,conceded=res["ga"],scored=res["gf"],prevented=max(0,usual-res["ga"]),
                         introduced=max(0,res["ga"]-usual),used=int(res["changed"]>0))
    save(OUT/"summary.json",totals);print(json.dumps(totals),flush=True)
