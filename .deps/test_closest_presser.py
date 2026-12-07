"""Matched medium fixtures and a fork of the actual #6/#7 replay."""
import json
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from closest_presser import GUIDE, geometry, handoff
from defensive_switch import SWITCH_RULES
from evaluate_inkling import DecisionCache, SCENARIO
from match_analysis import score_totals
from match_store import load_match, save
from player_context import messages_at, system_prompt
from pressure_controls import PRESSURE_RULES
from test_midfield_screen import CACHE, OUT as SCREEN, SOURCE, SEEDS, quality

OUT=SCREEN/"closest-presser"
FILMED=SCREEN/"switch-series-matches/development/repeat"
CLIP_SEED=7366


def configuration(variant="handoff"):
    cfg=json.loads((SOURCE/"features.json").read_text())
    if variant=="usual":
        return cfg
    guide=GUIDE
    rules=[SWITCH_RULES]
    if variant=="first-touch":
        from handoff_first_touch import GUIDE as touch_guide
        guide=touch_guide
        cfg["handoff_first_touch"]=True
    else:
        cfg["pressure"]={}
        rules.insert(0,PRESSURE_RULES)
        if variant=="window":
            cfg["handoff_window"]=json.loads((SCREEN/"switch-forecast/model.json").read_text())
    prompt="\n".join([system_prompt(12,SCENARIO,1,guide),*rules])
    return dict(cfg,defensive_switch={},closest_presser={"system":prompt})


def fork_clip(variant="handoff"):
    from football_loop import football,state
    from phase_controls import keys_for,native_controls,options
    from math import dist
    source=load_match(FILMED/f"match-{CLIP_SEED}.json")
    rows=source["decisions"]
    if variant=="danger-only":
        from test_danger_press import configuration as danger_configuration
        cfg=danger_configuration()
    else:
        cfg=configuration(variant)
    name,indices,_=native_controls(*options(cfg))
    keys=keys_for(*options(cfg))
    env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
        "game_engine_random_seed":CLIP_SEED,"episode_number":CLIP_SEED%2,"action_set":name,
        "render_resolution_x":960,"render_resolution_y":540})
    def record(raw,t,k,s):
        def metres(v):
            return [(float(x)*54.4,float(y)*83.6) for x,y in v]
        pos=metres(raw["left_team"]);opp=metres(raw["right_team"])
        who=int(raw["ball_owned_player"])
        nearest=min((i for i in range(1,len(pos)) if raw["left_team_active"][i]),
                    key=lambda i:dist(pos[i],opp[who])) if s["possession"][0]==1 else None
        return dict(tick=t,key=k,active=s["active"],pos=pos,opp=opp,ball=metres([raw["ball"][:2]])[0],
                    possession=s["possession"],score=s["score"],nearest=nearest)
    start,end=1036,1070
    try:
        raw=env.reset()[0]
        for row in rows[:start]:
            raw=env.step(indices[row["action"]])[0][0]
        snap=env.get_state()
        output={}
        for branch,fork in (("recorded",end+1),("first_closest",1042),("anticipate",start)):
            env.set_state(snap);raw=env.unwrapped.observation()[0]
            history=list(rows[start-30:start]);trace=[]
            for tick in range(start,end+1):
                s=state(raw,12,cfg)
                if tick<=fork or branch=="recorded":
                    assert s==rows[tick]["state"]
                request=None
                if tick<fork:
                    k=rows[tick]["reply"]
                else:
                    row=dict(frame=tick,state=s)
                    game=dict(view=12,features=cfg,system_prompt=source["system_prompt"],decisions=history+[row])
                    msg=messages_at(game,len(history))
                    request=msg[-1]["content"]
                    print(json.dumps([msg[0]["content"],request]),flush=True)
                    k=json.loads(input())
                item=record(raw,tick,k,s);item["request"]=request;trace.append(item)
                history.append(dict(frame=tick,state=s,reply=k,action=keys[k]))
                raw=env.step(indices[keys[k]])[0][0]
            output[branch]=trace
        filename="replay-traces.json" if variant=="handoff" else f"{variant}-replay-traces.json"
        save(OUT/filename,output)
    finally:
        env.close()


def hosted_fork(variant="handoff"):
    cache=DecisionCache(CACHE,"",(SOURCE/"sampler-checkpoint.txt").read_text().strip())
    try:
        flag="--engine" if variant=="handoff" else f"--{variant}-engine"
        with subprocess.Popen([str(ROOT/".football/bin/python"),"-u",__file__,flag],cwd=ROOT,
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1) as worker:
            for line in worker.stdout:
                system,prompt=json.loads(line)
                worker.stdin.write(json.dumps(cache.choose(prompt,system))+"\n");worker.stdin.flush()
            if worker.wait(): raise RuntimeError("Replay failed")
    finally:
        cache.db.close()


def audit(game):
    rows=game["decisions"];stats=Counter()
    for i,row in enumerate(rows):
        s=row["state"];f=geometry(s)
        if f is None: continue
        stats["opponent_carrier_ticks"]+=1
        nearest=f["closest"];active=s["active"];other=f["other"]
        if f["flank"] and f["gap"][other]<4:
            stats["fullback_with_near_support_ticks"]+=1
            if f["flank"]*(f["active_y"]-f["centre"])*54.4<0:
                stats["fullback_across_centre_backs_ticks"]+=1
        if f["keeper_distance"]<20:
            stats["carrier_inside_20m_ticks"]+=1
        timing=handoff(f)
        if timing:
            stats[timing+"_ticks"]+=1
        if row["reply"]=="w" and i+1<len(rows):
            nxt=rows[i+1]["state"];stats["switches"]+=1
            stats["next_shirt_is_nearest_before_switch"]+=int(nxt["active"]==nearest and nxt["active"]!=active)
            stats["next_shirt_is_intended"]+=int(bool(timing) and nxt["active"]==other)
            stats["left_original_shirt"]+=int(nxt["active"]!=active)
        if row["reply"]=="c":
            stats["press_starts"]+=1
            stats["press_by_closest"]+=int(nearest==active)
    return stats


def report(folder,seeds):
    counts=Counter();scores=[]
    for seed in seeds:
        g=load_match(folder/f"match-{seed}.json")
        assert g["finished"] and g["frames"]==len(g["decisions"])==3001 and g["seed"]==seed
        counts.update(audit(g));scores.append(g["score"])
    return dict(**score_totals(scores),scores=scores,defense=counts)


def run_fixtures(stage,seeds,variant="handoff"):
    def play(mode):
        if mode=="usual" and stage=="development":
            return report(SCREEN/"development/usual",seeds)
        folder=OUT/stage/mode;folder.mkdir(parents=True,exist_ok=True)
        cfg=configuration(mode)
        save(folder/"features.json",cfg)
        for f in ("sampler-checkpoint.txt","tactics.txt"):
            shutil.copyfile(SOURCE/f,folder/f)
        subprocess.run([str(ROOT/".training/bin/python"),"-u","evaluate_inkling.py",str(folder),
                        "--checkpoint",str(SOURCE/"sampler-checkpoint.txt"),"--view","12","--interval","1",
                        "--difficulty","medium","--cache",str(CACHE),"--seeds",*map(str,seeds)],cwd=ROOT,check=True)
        return report(folder,seeds)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={m:pool.submit(play,m) for m in ("usual",variant)}
        results={m:f.result() for m,f in futures.items()}
    result_name=stage if variant=="handoff" else f"{stage}-{variant}"
    save(OUT/f"{result_name}.json",results)
    print(stage,{m:(r["wins"],r["clean_wins"],r["goals_for"],r["goals_against"]) for m,r in results.items()},flush=True)
    return results


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    modes={"--engine":"handoff","--window-engine":"window","--first-touch-engine":"first-touch",
           "--danger-only-engine":"danger-only"}
    clips={key.replace("-engine","-clip"):value for key,value in modes.items()}
    cmd=sys.argv[1] if len(sys.argv)==2 else None
    if cmd in modes:
        fork_clip(modes[cmd])
    elif cmd in clips:
        hosted_fork(clips[cmd])
    elif sys.argv[1:]==["--first-touch"]:
        save(OUT/"first-touch-design.json",dict(development=SEEDS,confirmation=list(range(7661,7681)),
             criterion="Keep the closest-player handoff and choose a direction for the next touch. Use the original directional buttons after a handoff and keep the usual policy outside the handoff. Compare identical opponents and seeds."))
        r=run_fixtures("development",SEEDS,"first-touch")
        if quality(r["first-touch"])>quality(r["usual"]) and r["first-touch"]["wins"]>=r["usual"]["wins"]-1:
            run_fixtures("touch-confirmation",list(range(7661,7681)),"first-touch")
    elif sys.argv[1:]==["--window"]:
        save(OUT/"window-design.json",dict(development=SEEDS,confirmation=list(range(7641,7661)),
             criterion="Only intervene if the active fullback is drifting toward the middle or a centre-back is stepping out. Tell Inkling whether its nearest support can receive the switch here. Keep the same checkpoint and fallback. Use independent fixtures for confirmation."))
        r=run_fixtures("development",SEEDS,"window")
        if quality(r["window"])>quality(r["usual"]) and r["window"]["wins"]>=r["usual"]["wins"]-1:
            run_fixtures("window-confirmation",list(range(7641,7661)),"window")
    else:
        confirm=list(range(7621,7641))
        save(OUT/"design.json",dict(development=SEEDS,confirmation=confirm,filmed_seed=CLIP_SEED,
             comparison="Single-player handoff at the first closer teammate or a closing near tie. Same medium opponent, seeds, checkpoint and fallback. Count clean wins, goals conceded, goals scored, actual recipients and presses by the closest outfielder."))
        r=run_fixtures("development",SEEDS)
        if quality(r["handoff"])>quality(r["usual"]) and r["handoff"]["wins"]>=r["usual"]["wins"]-1:
            run_fixtures("confirmation",confirm)
