"""Compare interpretable action rankings in full medium football matches with passing statistics."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path
from hashlib import sha256
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from action_availability import INDEX
from collect_effective_play import OUT
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_analysis import score_totals
from match_store import save
from passing_reward import passing_stats
from player_context import KEY_TO_ACTION,messages_at
from test_recent_play import better,config,qualify,quality,verify,wait_for

RECIPES={"native":("native","all",1.),"effects":("effects","all",1.),
         "effects-half":("effects","all",.5),"effects-attack":("effects","attack",1.),
         "effects-defense":("effects","defense",1.)}


def recipe(name):
    target,scope,weight=RECIPES[name]
    return dict(**json.loads((OUT/"model.json").read_text()),target=target,scope=scope,weight=weight)


def match(job):
    stage,seed,variant=job;path=OUT/stage/variant/f"seed-{seed}.json"
    if path.exists():return json.loads(path.read_text())
    game,answers=config("effective",variant)
    rows=[];h=[];pressed=Counter()
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set="default",render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for tick in range(3001):
                s=state(raw,12,game["features"]);game["decisions"]=h+[dict(state=s,frame=tick)]
                system,prompt=messages_at(game,len(h));k=answers[system["content"]][prompt["content"]]
                pressed[k]+=1
                rows.append(dict(frame=tick,action=KEY_TO_ACTION[k],
                    state={name:s[name] for name in ("mode","possession","score","active","ball")}))
                h=(h+[dict(frame=tick,state=s,reply=k)])[-7:]
                obs,_,done,_=env.step(INDEX[k]);raw=obs[0];assert done==(tick==3000)
            end=state(raw,1)
        finally:env.close()
    record=dict(seed=seed,frames=3001,score=end["score"],buttons=pressed,
                passing=passing_stats(dict(decisions=rows,frames=3001,final_state=end)))
    save(path,record)
    return record


def run():
    stages={"development":list(range(9301,9317)),"validation":list(range(9317,9349)),
            "confirmation":list(range(9349,9409))}
    save(OUT/"match-design.json",dict(seeds=stages,variants=RECIPES,
        code_sha256=sha256((ROOT/"effective_play.py").read_bytes()).hexdigest(),
        selection="After sixteen development seeds, select the best two with at least 85% of the reference goals scored and within one win. On 32 validation seeds and 60 confirmation seeds require more clean wins without more concessions, at least 85% goals scored and within one win. Break equal records by completed passes. Verify full actual hosted and native decisions on three matches, then require 20 fresh clean medium wins before any hard matches."))
    audit=wait_for(OUT/"held-out.json");trained=audit["effect_head"];ordinary=audit["prior"]
    if trained["effect_nll"]>=ordinary["effect_nll"] and trained["effect_accuracy"]<=ordinary["effect_accuracy"]:
        save(OUT/"decision.json",dict(stopped="held-out decisions"));return
    variants=["usual",*RECIPES]
    for stage,seeds in stages.items():
        for v in variants:(OUT/stage/v).mkdir(parents=True,exist_ok=True)
        jobs=[(stage,s,v) for s in seeds for v in variants]
        with ProcessPoolExecutor(max_workers=4) as pool:data=list(pool.map(match,jobs))
        stats={}
        for v in variants:
            matched=[r for (_,_,k),r in zip(jobs,data) if k==v]
            total=Counter()
            for r in matched:total.update(r["passing"])
            scores=[r["score"] for r in matched]
            stats[v]=dict(**score_totals(scores),scores=scores,passing=dict(total))
        save(OUT/f"{stage}.json",stats);base=stats["usual"]
        print(stage,{k:(quality(v),v["passing"]["completed"]) for k,v in stats.items()},flush=True)
        options=[v for v in variants if v!="usual" and stats[v]["wins"]>=base["wins"]-1 and stats[v]["goals_for"]>=.85*base["goals_for"]]
        if stage!="development":options=[v for v in options if better(stats[v],base)]
        if not options:
            save(OUT/"decision.json",dict(stopped=stage,promoted=False));return
        finalists=sorted(options,key=lambda v:(quality(stats[v]),stats[v]["passing"].get("completed",0)),reverse=True)[:2 if stage=="development" else 1]
        variants=["usual",*finalists]
    qualify(verify("effective",OUT,finalists[0],seeds[::23],"confirmation"))


if __name__=="__main__":run()
