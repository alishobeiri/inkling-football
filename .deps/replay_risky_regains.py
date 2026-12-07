"""Try a wide clearance and a named outfield pass from the same pressured recovery."""
from collections import Counter
from functools import lru_cache
import json
from math import hypot
from pathlib import Path
import sqlite3
import sys

from audit_last_control import losses
from branch_runner_or_carrier import CACHE, LATEST, PARENT, SCENARIO, groups
from branch_return_run import collect
from evaluate_inkling import DecisionCache, simulator_slot
from match_store import load_match, save
from phase_controls import keys_for, native_controls, options
from player_context import messages_at
from regain_distribution import button, opportunity
from sampling_protocol import policy_id
from tactical_context import xy
from test_circulation import OUT as PROJECT

OUT=PROJECT/"risky-regains"
SPAN=150
MODES=("usual","clear","pass","clear_turn","pass_turn")


def starts(g, diagnostic):
    rows=g["decisions"]
    if diagnostic:
        return {e["first_control"]:dict(opportunity(rows,e["first_control"]),original_goal=e["goal_tick"])
                for e in losses(g) if e["goal"] and e["previous"]=="regain"
                and rows[e["last_control"]]["state"]["ball"][0]<-1/3}
    found,last={},-SPAN
    for t in range(1,len(rows)-SPAN):
        if t-last>=SPAN and (f:=opportunity(rows,t)):
            found[t],last=f,t
    return found


def engine(path, stage, boot_only=False, possession=False, pressured_kicks=False):
    from football_loop import football,state
    g=load_match(path)
    rows,fs,seed=g["decisions"],g["features"],g["seed"]
    if pressured_kicks:
        from replay_pressured_kicks import OUT as kick_folder, MODES as kick_modes, kick_button, kick_outcome, kick_points
        points=kick_points(g,stage)
    else:
        points=starts(g,stage=="four-goals") if stage!="settled" else {}
    if possession:
        from possession_pass import next_receiver,retain,route
        from replay_possession_pass import keep_points
        points=keep_points(g,points,stage)
    records=[]
    if points:
        cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
        assert cp==(PARENT/"sampler-checkpoint.txt").read_text().strip()
        name,ids,_=native_controls(*options(fs))
        keys=keys_for(*options(fs))
        db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
        @lru_cache(maxsize=4096)
        def choose(a,b):
            hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,a),b)).fetchone()
            if hit:
                return json.loads(hit[0])["key"]
            print(json.dumps([a,b]),flush=True)
            return json.loads(input())
        with simulator_slot():
            env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
                game_engine_random_seed=seed,episode_number=seed%2,action_set=name,render_resolution_x=960,render_resolution_y=540))
            try:
                raw=env.reset()[0]
                for i,r in enumerate(rows):
                    if i in points:
                        first=state(raw,12,fs)
                        assert first==r["state"]
                        f,snap=points[i],env.get_state()
                        result={}
                        modes=("usual","pass","clear","keep","keep_two") if possession else ("boot","drive") if boot_only else MODES
                        if pressured_kicks:
                            modes=kick_modes
                        for mode in modes:
                            env.set_state(snap)
                            hist=rows[:i].copy()
                            s,live=first,True
                            kicked=flight=first_other=first_tick=None
                            reached=False
                            immediate=[]
                            second=None
                            second_tick=None
                            first_plan=f.get("keep") if mode in ("keep","keep_two") else None
                            for j in range(SPAN):
                                hist.append(dict(state=s,frame=i+j))
                                if mode=="usual":
                                    key=rows[i+j]["reply"]
                                elif pressured_kicks:
                                    key=kick_button(mode,j,s,first,f) if live else None
                                    if key is None:
                                        live=False
                                        a,b=messages_at(dict(g,decisions=hist),len(hist)-1)
                                        key=choose(a["content"],b["content"])
                                elif mode in ("keep","keep_two"):
                                    if (mode=="keep_two" and first_plan and first_other==first_plan["target"] and
                                            second_tick is None and first_tick == j and s["active"]==first_plan["target"]):
                                        second=route(s)
                                        second_tick=j
                                        second_start=s
                                        live=second is not None
                                    if live and second and second_tick is not None:
                                        key=button("pass",j-second_tick,s,second_start,second)
                                    elif live and first_plan and first_other is None:
                                        key=button("pass",j,s,first,first_plan)
                                    else:
                                        key=None
                                    if key is None:
                                        live=False
                                        a,b=messages_at(dict(g,decisions=hist),len(hist)-1)
                                        key=choose(a["content"],b["content"])
                                else:
                                    key=button(mode,j,s,first,f) if live else None
                                    if key is None:
                                        live=False
                                        a,b=messages_at(dict(g,decisions=hist),len(hist)-1)
                                        key=choose(a["content"],b["content"])
                                if j<8:
                                    immediate.append(key)
                                if kicked is None and (live or mode=="usual") and key in ("h","l","p","s") and s["possession"]==first["possession"] and s["active"]==first["active"] and j<8:
                                    kicked=j
                                hist[-1].update(reply=key,action=keys[key])
                                obs,_,done,_=env.step(ids[keys[key]])
                                assert not done
                                z=state(obs[0],12,fs)
                                if mode=="usual":
                                    assert z==rows[i+j+1]["state"]
                                if first_other is None:
                                    if z["mode"]=="normal" and z["score"]==first["score"]:
                                        reached |= z["ball"][0] >= -1/3
                                    if (flight is None and kicked is not None and j-kicked<=12 and z["possession"][0]==-1
                                            and hypot(*xy(z["ball_direction"]))*54.4>.8):
                                        flight=j+1
                                    if z["score"]!=first["score"] or z["mode"]!="normal":
                                        first_other="stoppage"
                                    elif z["possession"][0]==1:
                                        first_other="opponent"
                                    elif z["possession"][0]==0 and z["possession"][1]!=first["active"]:
                                        first_other=z["possession"][1]
                                    if first_other is not None:
                                        first_tick=j+1
                                s=z
                            result[mode]=dict(gf=s["score"][0]-first["score"][0],ga=s["score"][1]-first["score"][1],
                                other=first_other,tick=first_tick,kick_tick=kicked,launch_tick=flight,out_of_third=reached,
                                buttons=immediate if stage=="four-goals" else None)
                            if pressured_kicks:
                                result[mode].update(kick_outcome([r["state"] for r in hist[i:]]+[s]))
                            if possession:
                                segment=hist[i:]+[dict(state=s,frame=i+SPAN)]
                                result[mode].update(retain(segment),offered_second=second is not None)
                                if mode in ("keep","keep_two"):
                                    result[mode]["intended_first"]=bool(first_plan and first_other==first_plan["target"])
                                    result[mode]["intended_second"]=bool(second and next_receiver(
                                        segment[second_tick+1:],first["score"],second_start["active"])==second["target"])
                        records.append(dict(seed=seed,tick=i,facts=f,outcomes=result))
                        env.set_state(snap)
                    raw=env.step(ids[r["action"]])[0][0]
                assert state(raw,12,fs)==g["final_state"]
            finally:
                env.close()
                db.close()
    dest=kick_folder if pressured_kicks else OUT/"possession-pass" if possession else OUT/"shot-clearance" if boot_only else OUT
    save(dest/stage/path.name.replace("match-","seed-"),dict(records=records))


def tally(rows,mode):
    v=Counter()
    for r in rows:
        o=r["outcomes"][mode]
        v.update(cases=1,gf=o["gf"],ga=o["ga"],launched=o["launch_tick"] is not None,ordered=o["kick_tick"] is not None,
                 teammate=isinstance(o["other"],int),intended=isinstance(o["other"],int) and o["other"]==r["facts"]["target"],
                 opponent=o["other"]=="opponent",stoppage=o["other"]=="stoppage",out_of_third=o["out_of_third"])
    return v


if __name__=="__main__" and sys.argv[1:2]==["--engine"]:
    engine(Path(sys.argv[2]),sys.argv[3])
elif __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    sets=groups()
    cohorts={"four-goals":sorted(LATEST.glob("match-*.json")),"development":sets["train"][:40],"confirmation":sets["test"]}
    save(OUT/"design.json",dict(groups={k:[p.name for p in v] for k,v in cohorts.items()},method=(
        "Restore the moment a controlled outfielder regains the ball from an opponent in our defensive third "
        "with a defender within three metres. In each state reproduce the original trajectory, a diagonal "
        "upfield loft toward the near touchline, and a short pass aimed at a specific outfield teammate. "
        "For each try kicking immediately and aiming during wind-up, or aiming for a tick before kicking. "
        "Classify the outlet as clear only from the initial observed lane and receiver cover. Record actual "
        "flight, the first subsequent controller or stoppage, whether the ball escaped the third before this, "
        "and both goal totals over 15 seconds. Show the four selected losses separately. Use ordinary regains "
        "from 40 and 60 other medium games to check for transfer.")))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        for stage,paths in cohorts.items():
            rows=collect(paths,stage,cache,OUT,__file__)
            report={}
            for split,rs in (("all",rows),("open",[r for r in rows if r["facts"]["clear"]]),
                             ("covered",[r for r in rows if not r["facts"]["clear"]])):
                report[split]={m:tally(rs,m) for m in MODES}
                report[split]["pass_if_open"]=sum((tally([r],"pass" if r["facts"]["clear"] else "clear") for r in rs),Counter())
            if stage=="four-goals":
                assert len(rows)==4 and report["all"]["usual"]["ga"]==4
                report["events"]=rows
            save(OUT/(stage+".json"),report)
            print(stage,report["all"],flush=True)
    finally:
        cache.db.close()
