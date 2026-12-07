"""Replay the wind-up and delivery of a one-two with the passer and receiver in the same positions."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

from branch_box_approach import CACHE, PARENT, ROOT, SCENARIO, groups
from evaluate_inkling import DecisionCache, simulator_slot
from match_store import load_match, save
from onside_passing import margin
from passing_targets import held_key
from phase_controls import keys_for,native_controls,options
from player_context import messages_at
from return_run import opportunity
from sampling_protocol import policy_id
from test_box_and_return import PASS

OUT = PASS/"paired-windup"
HORIZON = 120


def engine(path,group,third=False,protect=False):
    from football_loop import football,state
    g = load_match(path)
    rows,fs,seed = g["decisions"],g["features"],g["seed"]
    cp = (path.parent/"sampler-checkpoint.txt").read_text().strip()
    assert cp == (PARENT/"sampler-checkpoint.txt").read_text().strip()
    names,ids,_ = native_controls(*options(fs))
    actions = keys_for(*options(fs))
    db = sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=4096)
    def play(a,b):
        q = db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,a),b)).fetchone()
        if q:
            return json.loads(q[0])["key"]
        print(json.dumps([a,b]),flush=True)
        return json.loads(input())
    starts,prior = {},None
    for i in range(len(rows)-HORIZON):
        if third:
            from receive_outlet import read, still_open
            cue=read(rows,i)
            if cue and cue["depth"]<=54.4 and cue["gap"]<=4.5:
                starts[i]=cue
            continue
        cue = opportunity(rows,i)
        if cue and cue["launch"] != prior:
            starts[i],prior = cue,cue["launch"]
    records = []
    with simulator_slot():
        env = football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
        try:
            raw = env.reset()[0]
            for i,r in enumerate(rows):
                if i in starts:
                    snap = env.get_state()
                    orig, cue = r["state"],starts[i]
                    assert state(raw,12,fs) == orig
                    receiver = cue["receiver"] if third else cue["passer"]
                    outcomes = {}
                    modes=("usual","aim_then_kick","touch_then_kick") if third else ("usual","aim_then_kick","kick_then_aim")
                    if protect:
                        modes=("usual","close_control","close_control_turn")
                    for m in modes:
                        env.set_state(snap)
                        s = orig
                        history = rows[max(0,i-90):i].copy()
                        plan = True
                        kick = None
                        first = None
                        follow = 0
                        enabled_at = None
                        sheltered = False
                        aim = cue["head"]
                        for j in range(HORIZON):
                            t = i+j
                            key = None
                            if m == "usual":
                                key = rows[t]["reply"]
                            else:
                                history.append(dict(frame=t,state=s))
                                if (s["score"] != orig["score"] or s["mode"] != "normal" or
                                        s["possession"] != orig["possession"] or s["active"] != orig["active"]):
                                    plan = False
                                if protect:
                                    if plan and enabled_at is None and j<=1:
                                        if "sprint" in s["sticky"]:
                                            key="R"
                                        elif "dribble" not in s["sticky"]:
                                            key="d"
                                            enabled_at=j
                                    elif enabled_at is not None and not sheltered:
                                        if not plan or j-enabled_at>3:
                                            key="D" if "dribble" in s["sticky"] else None
                                            sheltered=True
                                        else:
                                            key=cue["touch"] if m=="close_control_turn" and j==enabled_at+1 else "5"
                                elif plan:
                                    aiming_tick=3 if m=="touch_then_kick" else 0
                                    if third and kick is None and j>=aiming_tick:
                                        aim=still_open(s,history[-2]["state"],receiver)
                                    if kick is None and (margin(s,receiver) > -.5 or aim is None):
                                        plan = False
                                    elif m=="touch_then_kick" and j<aiming_tick:
                                        key=cue["touch"]
                                    elif m in ("aim_then_kick","touch_then_kick") and j==aiming_tick and held_key(s)!=aim:
                                        key=aim
                                    elif third and kick is None and held_key(s)!=aim:
                                        plan=False
                                    elif kick is None:
                                        key,kick = "p",j
                                    elif j-kick <= 7:
                                        key = "5" if held_key(s) == aim else aim
                                        follow += 1
                                if key is None:
                                    a,b = messages_at(dict(g,decisions=history),len(history)-1)
                                    key = play(a["content"],b["content"])
                                history[-1].update(reply=key,action=actions[key])
                            raw_next,_,done,_ = env.step(ids[actions[key]])
                            assert not done
                            s = state(raw_next[0],12,fs)
                            if protect and m!="usual" and key=="d" and s["active"]==orig["active"] and s["mode"]=="normal":
                                assert "dribble" in s["sticky"] and "sprint" not in s["sticky"]
                            if m == "usual":
                                assert s == rows[t+1]["state"]
                            if first is None and j < 40:
                                side,n = s["possession"]
                                if s["score"] != orig["score"] or s["mode"] != "normal":
                                    first = "stoppage"
                                elif side == 1:
                                    first = "intercepted"
                                elif side == 0 and n != orig["active"]:
                                    first = ("third player" if third else "return") if n == receiver else "other teammate"
                        outcomes[m] = dict(gf=s["score"][0]-orig["score"][0],ga=s["score"][1]-orig["score"][1],
                                           first=first,kick=kick,follow=follow)
                    env.set_state(snap)
                    records.append(dict(seed=seed,tick=i,**cue,outcomes=outcomes))
                raw = env.step(ids[r["action"]])[0][0]
            assert state(raw,12,fs) == g["final_state"]
        finally:
            env.close()
            db.close()
    source=PASS.parent/"third-player-outlet"/("close-control" if protect else "replays") if third else OUT
    save(source/group/path.name.replace("match-","seed-"),dict(seed=seed,records=records))


def collect(paths,group,cache,output=OUT,engine_script=__file__):
    (output/group).mkdir(exist_ok=True)
    def run(path):
        dest = output/group/path.name.replace("match-","seed-")
        if not dest.is_file():
            with subprocess.Popen([str(ROOT/".football/bin/python"),"-u",engine_script,"--engine",str(path),group],cwd=ROOT,
                                  text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
                for line in p.stdout:
                    a,b = json.loads(line)
                    p.stdin.write(json.dumps(cache.choose(b,a))+"\n")
                    p.stdin.flush()
                if p.wait():
                    raise RuntimeError(path)
        return json.loads(dest.read_text())["records"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        return [c for a in pool.map(run,paths) for c in a]


def count(cases,mode):
    c = Counter()
    for record in cases:
        o = record["outcomes"][mode]
        c.update(cases=1,gf=o["gf"],ga=o["ga"],completed_return=o["first"]=="return",
                 interceptions=o["first"]=="intercepted")
    return c


def qualifies(a,b):
    return (a["completed_return"]>b["completed_return"] and a["ga"]<=b["ga"] and a["gf"]>=b["gf"]
            and (a["ga"]<b["ga"] or a["gf"]>b["gf"]))


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    splits = groups()
    save(OUT/"design.json",dict(method="One decision per genuine completed pass with the original passer running "
         "into a reachable onside lane. Compare the original with aiming then pressing short pass, or pressing "
         "short pass then aiming during the wind-up. Maintain aim for at most seven ticks while the same player "
         "still owns the ball. Inkling resumes its normal play immediately thereafter. Select on 100 fixtures, "
         "require more returns, no worse goal totals and a strict scoring improvement again on sixty others.",
         groups={k:[str(p) for p in v] for k,v in splits.items()},horizon=HORIZON))
    cache = DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    modes = ("usual","aim_then_kick","kick_then_aim")
    try:
        for group,paths in splits.items():
            cases = collect(paths,group,cache)
            r = {m:count(cases,m) for m in modes}
            save(OUT/(group+".json"),r)
            print(group,r,flush=True)
            valid = [m for m in modes[1:] if qualifies(r[m],r["usual"])]
            if not valid:
                save(OUT/"decision.json",dict(stopped=group))
                return
            best = max(valid,key=lambda m:(-r[m]["ga"],r[m]["gf"],r[m]["completed_return"]))
            modes = ("usual", best)
        save(OUT/"decision.json",dict(advance=True, selected=best))
    finally:
        cache.db.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
