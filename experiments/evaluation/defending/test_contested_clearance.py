"""Fork native races for a through ball, comparing sampled Inkling decisions from identical states."""
import json
import sqlite3
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from compare_dribble_pursuit import ROOT, CACHE
from branch_return_run import collect
from contested_clearance import SYSTEM, first
from evaluate_inkling import DecisionCache, simulator_slot
from match_store import load_match, save
from phase_controls import native_controls, options, keys_for
from player_context import messages_at
from sampling_protocol import policy_id

OUT=ROOT/"runs/hard-development/contested-clearance"
SOURCE=ROOT/"runs/staged-reliability/medium/20261203T070641289173Z"
OLD=ROOT/"runs/hard-development/keeper-loft-target"
MODES=("usual","clear","control","slide")
WINDOW=100
FOCAL={1515230528:2496,1873293128:787,15827:811,15832:2337}
SUPPORT={1873293128:(1161,1286),1966493339:(189,255)}
RESTART={1873293128:(1182,1286),1966493339:(212,255),15844:(2529,2588)}


def openings(game, fast=False):
    result=[]
    for i in range(len(game["decisions"])-WINDOW):
        if ((not result or i-result[-1]>=WINDOW) and first(game["decisions"],i)
                and (not fast or game["decisions"][i]["state"]["ball_direction"][0]*54.4<-.9)):
            result.append(i)
    return result


def engine(path,group):
    from football_loop import football,state
    g=load_match(path);rows,fs,seed=g["decisions"],g["features"],g["seed"]
    support=group=="offside-goals"
    restart=group=="restart-goals"
    if support:
        starts={SUPPORT[seed][0]}
    elif restart:
        starts={RESTART[seed][0]}
    else:
        starts={FOCAL[seed]} if group=="known-goals" else set(openings(g,group.startswith("fast-")))
        assert all(first(rows,t) is not None for t in starts)
    cfg={m:dict(fs,contested_clearance=dict(mode=m,system=SYSTEM)) for m in MODES[1:]}
    if group.startswith("fast-"):
        cfg={"fast_clear":dict(fs,contested_clearance=dict(mode="fast_clear",system=SYSTEM))}
    if support:
        from onside_support import SYSTEM as ON_SYSTEM
        cfg={"support":dict(fs,onside_support={"mode":"support","system":ON_SYSTEM})}
    if restart:
        from restart_reception import SYSTEM as SET_SYSTEM
        model=json.loads((OUT.parent/"restart-reception/model.json").read_text())
        cfg={m:dict(fs,restart_reception=dict(mode=m,system=SET_SYSTEM,model=model)) for m in ("meet","cover")}
    name,ids,_=native_controls(*options(fs)); keys=keys_for(*options(fs))
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    checkpoint=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    @lru_cache(maxsize=4096)
    def choose(system,text):
        v=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(checkpoint,system),text)).fetchone()
        if v:return json.loads(v[0])["key"]
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    records=[]
    with simulator_slot():
        env=football.create_environment(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],
                representation="raw",other_config_options=dict(action_set=name,game_engine_random_seed=seed,episode_number=seed%2,
                render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for i,row in enumerate(rows):
                if i in starts:
                    s=row["state"];snap=env.get_state()
                    assert state(raw,12,fs)==s
                    results={}
                    for m in ("usual",*cfg):
                        z=s;env.set_state(snap);hist=rows[:i].copy()
                        regained=box=False;streak=0;first_change=None
                        whistles=[]
                        end=(SUPPORT if support else RESTART)[seed][1]+6 if support or restart else i+WINDOW
                        for tick in range(i,end):
                            if m=="usual":key=rows[tick]["reply"]
                            else:
                                hist.append(dict(frame=tick,state=z))
                                system,observation=messages_at(dict(g,features=cfg[m],decisions=hist),tick)
                                key=choose(system["content"],observation["content"])
                                hist[-1].update(reply=key,action=keys[key])
                            if first_change is None and key!=rows[tick]["reply"]:
                                assert z==rows[tick]["state"]
                                first_change=dict(tick=tick,was=rows[tick]["reply"],now=key)
                            if support:
                                before_mode=z["mode"];before_kick=env.get_state()
                            result,_,done,_=env.step(ids[keys[key]])
                            z=state(result[0],12,fs)
                            if m=="usual":assert z==rows[tick+1]["state"]
                            if support and z["mode"]=="free_kick" and before_mode!="free_kick":
                                after_kick=env.get_state()
                                env.set_state(before_kick)
                                native=env.unwrapped._env._env
                                native.config.offsides=False
                                try:continued=env.step(ids[keys[key]])[0][0]["game_mode"]==0
                                finally:
                                    native.config.offsides=True
                                    env.set_state(after_kick)
                                if continued:whistles.append(tick)
                            if done or z["score"]!=s["score"] or not (support or restart) and z["mode"]!="normal":break
                            box |= z["possession"][0]==1 and z["ball"][0]*54.4<=-37.9 and abs(z["ball"][1])*83.6<20.16
                            streak=streak+1 if z["possession"][0]==0 else 0
                            regained |= streak>=5
                        results[m]=dict(ga=z["score"][1]-s["score"][1],gf=z["score"][0]-s["score"][0],box=box,
                                        regained=regained,first_change=first_change,ended=z["mode"],finish=tick+1)
                        if support:results[m]["offside_calls"]=whistles
                    records.append(dict(seed=seed,tick=i,results=results));env.set_state(snap)
                raw=env.step(ids[row["action"]])[0][0]
            assert state(raw,12,fs)==g["final_state"]
        finally:
            env.close();db.close()
    save(OUT/group/path.name.replace("match-","seed-"),dict(records=records))


def main(group_name=None):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    groups={"hard":sorted((OLD/"development/hard/to_keeper").glob("match-*.json"))[:10],
            "medium":sorted((OLD/"development/medium/to_keeper").glob("match-*.json"))[:10]}
    if group_name=="offside-goals":
        groups={group_name:[SOURCE/f"match-{n}.json" for n in SUPPORT]}
    elif group_name=="restart-goals":
        groups={group_name:[(SOURCE if n>100000 else OLD/"confirmation/medium/to_keeper")/f"match-{n}.json" for n in RESTART]}
    elif group_name=="known-goals":
        groups={"known-goals":[(SOURCE if n>100000 else OLD/"confirmation/hard/to_keeper")/f"match-{n}.json" for n in FOCAL]}
    elif group_name=="fast":
        groups={"fast-hard":[OLD/f"confirmation/hard/to_keeper/match-{s}.json" for s in range(15845,15865)],
                "fast-medium":[OLD/f"confirmation/medium/to_keeper/match-{s}.json" for s in range(15825,15844)]}
        save(OUT/"fast-design.json",dict(groups={k:[p.stem for p in v] for k,v in groups.items()},
             method="Only the first eligible contest with the ball travelling at least 9 metres per second toward our goal. Count every qualifying window independent of subsequent events. Compare the unchanged frozen player on each state. Require no additional goals against, at least as many sustained regains pooled and a strict improvement in regains or goals conceded before full matches."))
    else:
        save(OUT/"race-design.json",dict(seeds={k:[p.stem for p in v] for k,v in groups.items()},horizon=WINDOW,
            method="Use all first eligible contests spaced by ten seconds on ten hard and ten medium matches. Stop the window at a restart or goal. Regain requires five consecutive observations of our possession. Replay the original trajectory exactly. All alternative buttons are selected by the same hosted player."))
    cache=DecisionCache(CACHE,"",(SOURCE/"sampler-checkpoint.txt").read_text().strip())
    try:
        for group,paths in groups.items():
            cases=collect(paths,group,cache,OUT,__file__)
            totals={}
            for m in cases[0]["results"] if cases else MODES:
                c=Counter()
                for r in cases:
                    o=r["results"][m]
                    c.update(cases=1,changed=o["first_change"] is not None,ga=o["ga"],gf=o["gf"],box=o["box"],regained=o["regained"],
                             foul_restart=o["ended"] in ("free_kick","penalty"))
                totals[m]=c
            print(group,totals,flush=True)
            save(OUT/f"{group}-races.json",dict(totals=totals,records=cases))
    finally:cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    else:main(sys.argv[1] if len(sys.argv)>1 else None)
