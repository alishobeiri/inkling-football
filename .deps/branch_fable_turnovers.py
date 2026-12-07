"""Test four first buttons at recorded turnovers, then let the same hosted player react for 20 s."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from math import hypot
from pathlib import Path
import sqlite3
import subprocess
import sys

from audit_turnover_steps import OUT, events, bearing_velocity, metres
from evaluate_inkling import DecisionCache, SCENARIO, simulator_slot
from match_store import load_match, save
from phase_controls import native_controls, keys_for, options
from player_context import messages_at
from sampling_protocol import policy_id
from tactical_context import direction, xy
from test_restart_flight import CACHE, ROOT

SOURCE = ROOT / "runs/staged-reliability/medium/20261202T100026061710Z"
DEST = OUT / "fable-first-button"


def engine(path):
    from football_loop import football, state
    game = load_match(path)
    rows,fs,seed = game["decisions"],game["features"],game["seed"]
    cp = (SOURCE/"sampler-checkpoint.txt").read_text().strip()
    db = sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)

    @lru_cache(maxsize=4096)
    def choose(system, text):
        hit = db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if hit:
            return json.loads(hit[0])["key"]
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())

    eligible = [c for c in events(game) if c["stable"] and c["gap"]>=1]
    away = [c for c in eligible if c["away"]]
    matched = []
    for c in away:
        nearby = [v for v in eligible if not v["away"] and v["movement"]>.25 and v not in matched]
        if nearby:
            matched.append(min(nearby,key=lambda v:(v["goal_side"]!=c["goal_side"],
                (v["gap"]>v["support_gap"])!=(c["gap"]>c["support_gap"]),abs(v["gap"]-c["gap"]))))
    starts = {c["tick"]:c for c in [*away,*matched]}
    records = []
    if starts:
        names,idx,_ = native_controls(*options(fs))
        buttons = {k:idx[v] for k,v in keys_for(*options(fs)).items()}
        with simulator_slot():
            env = football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
                game_engine_random_seed=seed,episode_number=seed%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
            try:
                obs = env.reset()[0]
                for t,r in enumerate(rows[:max(starts)+1]):
                    if t in starts:
                        s = state(obs,12,fs)
                        assert s==r["state"]
                        n = s["active"]
                        mx,my = xy(s["ours"][n])
                        bx,by = xy(s["ball"])
                        gv = hypot(bx+1,by)
                        depth = min(.34,max(.07,bx-mx))
                        ratio = min(1.,depth/max(.001,gv))
                        lane = (bx-(bx+1)*ratio,by*(1-ratio))
                        plans = dict(recorded=r["reply"],turn=direction((bx,by),(mx,my)),
                                     screen=direction(lane,(mx,my)),switch="w")
                        snap = env.get_state()
                        outcomes = {}
                        for key in dict.fromkeys(plans.values()):
                            env.set_state(snap)
                            st = s
                            h = rows[max(0,t-90):t]
                            radial = None
                            same_shirt = True
                            regained = None
                            goals = []
                            horizon = min(200,3000-t)
                            for j in range(horizon):
                                if j:
                                    game["decisions"] = h+[dict(state=st,frame=t+j)]
                                    a,b = messages_at(game,len(h))
                                    button = choose(a["content"],b["content"])
                                else:
                                    button = key
                                if key==r["reply"]:
                                    assert button==rows[t+j]["reply"]
                                h = (h+[dict(state=st,frame=t+j,reply=button)])[-90:]
                                raw = env.step(buttons[button])[0][0]
                                next_state = state(raw,12,fs)
                                if key==r["reply"]:
                                    assert next_state==rows[t+j+1]["state"]
                                if next_state["score"]!=st["score"]:
                                    goals.append((j+1,next_state["score"]))
                                st = next_state
                                if regained is None and st["mode"]=="normal" and st["possession"][0]==0:
                                    regained = j+1
                                if j<3 and st["active"]!=n:
                                    same_shirt=False
                                if j==2:
                                    pos = metres(st["ours"][n])
                                    original = metres(s["ours"][n])
                                    radial = bearing_velocity(original,metres(s["ball"]),(pos[0]-original[0],pos[1]-original[1]))
                            outcomes[key] = dict(gf=st["score"][0]-s["score"][0],ga=st["score"][1]-s["score"][1],
                                                 regain=regained,goals=goals,radial=radial,same_shirt=same_shirt)
                        env.set_state(snap)
                        records.append(dict(tick=t,shirt=n,away=starts[t]["away"],gap=starts[t]["gap"],
                                            plans=plans,outcomes=outcomes,horizon=horizon))
                    obs = env.step(buttons[r["reply"]])[0][0]
            finally:
                env.close()
    db.close()
    save(DEST/f"seed-{seed}.json",dict(seed=seed,records=records))


def collect(path,cache):
    out = DEST/path.name.replace("match-","seed-")
    if out.exists():
        return
    with subprocess.Popen([str(ROOT/".football/bin/python"),"-u",__file__,"--engine",str(path)],
                          cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as p:
        for line in p.stdout:
            system,prompt=json.loads(line)
            p.stdin.write(json.dumps(cache.choose(prompt,system))+"\n")
            p.stdin.flush()
        if p.wait():
            raise RuntimeError(path)


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    DEST.mkdir(exist_ok=True)
    paths = sorted(SOURCE.glob("match-*.json"))
    cache = DecisionCache(CACHE,"",(SOURCE/"sampler-checkpoint.txt").read_text().strip())
    try:
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(lambda p:collect(p,cache),paths))
    finally:
        cache.db.close()
    records = [dict(seed=d["seed"],**r) for p in sorted(DEST.glob("seed-*.json"))
               for d in [json.loads(p.read_text())] for r in d["records"]]
    report = {}
    for name, flag in (("away",True),("toward",False)):
        totals = {}
        for mode in ("recorded","turn","screen","switch"):
            counts = Counter()
            for c in records:
                if c["away"] != flag:
                    continue
                x=c["outcomes"][c["plans"][mode]]
                counts.update(cases=1,gf=x["gf"],ga=x["ga"],regained_2s=x["regain"] is not None and x["regain"]<=20)
            totals[mode]=counts
        report[name]=totals
    save(DEST/"result.json",dict(matches=len(paths),comparison=report,
        interpretation="Retrospective replay of all measurable retreats in the Fable qualification, with one toward-ball "
        "control per retreat from the same match where possible. Only the first button is intervened on. The original "
        "hosted policy observes and plays each subsequent decision. Scores cover the following 20 s or the final whistle."))
    print(report,flush=True)


if __name__=="__main__":
    if "--engine" in sys.argv:
        engine(Path(sys.argv[-1]))
    else:
        main()
