"""Replay the same defender choosing between a nearby carrier and an onside runner."""
from collections import Counter
from functools import lru_cache
import json
from math import dist
from pathlib import Path
import sqlite3
import sys

from audit_attack_origins import origins
from branch_guard_receiver import CACHE, PARENT, ROOT, SCENARIO, groups
from branch_return_run import collect
from evaluate_inkling import DecisionCache, simulator_slot
from mark_or_press import read
from match_store import load_match, save
from phase_controls import keys_for, native_controls, options
from player_context import messages_at
from sampling_protocol import policy_id
from tactical_context import xy

OUT = ROOT / "runs/tinker-imitation/concession-risk/defensive-intent/paired-runner-or-carrier"
LATEST = ROOT / "runs/staged-reliability/medium/20261202T232920540209Z"
SPAN = 150


def role(f):
    if not f["covered"] and f["helper"]:
        return "mark"
    if f["gap"] <= 3.5 and (f["covered"] or f["exposed"]):
        return "press"
    return "usual"


def points(g, diagnostic):
    rows = g["decisions"]
    if diagnostic:
        starts = {}
        for a in origins(g)[0]:
            if a["goals"]:
                for i in range(a["tick"], min(a["goal_tick"],len(rows)-SPAN)):
                    if f := read(rows[i]["state"]):
                        starts[i] = f
                        break
        return starts
    starts, last = {}, -SPAN
    for i in range(len(rows)-SPAN):
        if i-last >= SPAN and (f := read(rows[i]["state"])):
            starts[i], last = f, i
    return starts


def engine(path, stage, angle_only=False):
    from football_loop import football, state
    g = load_match(path)
    rows, seed = g["decisions"], g["seed"]
    starts = points(g, stage in ("goals","illustration"))
    records = []
    if starts:
        fs = dict(g["features"], mark_or_press={})
        name, ids, _ = native_controls(*options(fs))
        keys = keys_for(*options(fs))
        model = (path.parent / "sampler-checkpoint.txt").read_text().strip()
        assert model == (PARENT / "sampler-checkpoint.txt").read_text().strip()
        db = sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro", uri=True)

        @lru_cache(maxsize=4096)
        def choose(a,b):
            hit = db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",
                             (policy_id(model,a),b)).fetchone()
            if hit:
                return json.loads(hit[0])["key"]
            print(json.dumps([a,b]), flush=True)
            return json.loads(input())

        with simulator_slot():
            env = football.create_environment(env_name=SCENARIO, representation="raw",
                  other_config_options=dict(game_engine_random_seed=seed, episode_number=seed%2,
                    action_set=name, render_resolution_x=960, render_resolution_y=540))
            try:
                raw = env.reset()[0]
                for i, row in enumerate(rows):
                    if i in starts:
                        first = state(raw,12,fs)
                        assert first == row["state"]
                        f, snap = starts[i], env.get_state()
                        results = {}
                        for m in (("angle",) if angle_only else ("usual","mark","press")):
                            env.set_state(snap)
                            hist = rows[max(0,i-100):i].copy()
                            s, committed, phase = first, True, True
                            regain = None
                            received = False
                            distance_at_handoff = None
                            steps = 0
                            trace = []
                            pressure_started = False
                            for j in range(SPAN):
                                hist.append(dict(state=s,frame=i+j))
                                same = (s["active"] == first["active"] and s["score"] == first["score"]
                                        and s["possession"] == first["possession"] and s["mode"] == "normal")
                                key = None
                                if m == "usual":
                                    key = rows[i+j]["reply"]
                                elif committed and m == "mark" and same and j < 10:
                                    cue = f if j == 0 else read(s, runner=f["runner"])
                                    if cue:
                                        key = cue["mark"]
                                elif committed and m == "press":
                                    if j == 0:
                                        key = "c"
                                    elif "pressure" in s["sticky"]:
                                        near = dist(xy(s["ball"]), xy(s["ours"][s["active"]]))*54.4 <= 6
                                        key = "5" if same and j < 10 and near else "C"
                                        if key == "C":
                                            committed = False
                                elif committed and m == "angle":
                                    from cover_shadow import approach
                                    if "pressure" in s["sticky"]:
                                        near = dist(xy(s["ball"]),xy(s["ours"][s["active"]]))*54.4 <= 6
                                        key = "5" if same and near and j < 10 else "C"
                                        if key == "C":
                                            committed = False
                                    elif same and j < 10 and dist(xy(s["ball"]),xy(s["ours"][s["active"]]))*54.4 <= 7:
                                        key = approach(s, f["runner"])
                                        pressure_started |= key == "c"
                                if key is None:
                                    committed = False
                                    a,b = messages_at(dict(g,decisions=hist),len(hist)-1)
                                    key = choose(a["content"], b["content"])
                                if m != "usual" and committed:
                                    steps += 1
                                hist[-1].update(reply=key, action=keys[key])
                                if stage == "illustration":
                                    trace.append(key)
                                obs, _, done, _ = env.step(ids[keys[key]])
                                assert not done
                                s = state(obs[0],12,fs)
                                if m == "usual":
                                    assert s == rows[i+j+1]["state"]
                                if m == "press" and j == 0 and same and s["mode"] == "normal" and s["score"] == first["score"]:
                                    assert "pressure" in s["sticky"]
                                if j == 9:
                                    distance_at_handoff = round(dist(xy(s["ours"][first["active"]]),xy(s["theirs"][f["runner"]]))*54.4, 2)
                                if phase and s["mode"] == "normal" and s["score"] == first["score"]:
                                    received |= s["possession"] == [1,f["runner"]]
                                    if s["possession"][0] == 0:
                                        regain, phase = j+1, False
                                else:
                                    phase = False
                            results[m] = dict(gf=s["score"][0]-first["score"][0], ga=s["score"][1]-first["score"][1],
                                received=received, regained=regain is not None, regain_ticks=regain, steps=steps, runner_gap=distance_at_handoff)
                            if trace:
                                results[m]["buttons"] = trace
                            if angle_only:
                                results[m]["pressure_started"] = pressure_started
                        records.append(dict(seed=seed,tick=i,facts=f,role=role(f),outcomes=results))
                        env.set_state(snap)
                    raw = env.step(ids[row["action"]])[0][0]
                assert state(raw,12,fs) == g["final_state"]
            finally:
                env.close()
                db.close()
    dest = OUT/"angled-approach" if angle_only else OUT
    save(dest/stage/path.name.replace("match-","seed-"),dict(records=records))


def main():
    OUT.mkdir(exist_ok=True)
    sets = groups()
    cohorts = dict(goals=sorted(LATEST.glob("match-*.json")), development=sets["train"][:40], confirmation=sets["test"])
    save(OUT/"design.json",dict(cohorts={k:[p.name for p in v] for k,v in cohorts.items()},
        method="Use identical positions with both a reachable onside run and a carrier within six metres. "
               "Compare original, track until cover/handoff or one second, press personally until beaten or one second. "
               "Role rule follows an uncovered runner if another defender is closer to the ball, or presses within "
               "3.5 m when the runner is covered or the touch exposed; otherwise use the original. The goal-selected "
               "positions are diagnostic. For promotion the prespecified role rule must hold goals for, reduce "
               "goals against or runner receptions, and regress on neither, in each independent cohort."))
    cache = DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        for stage, paths in cohorts.items():
            records = collect(paths,stage,cache,OUT,__file__)
            counts = {m:Counter() for m in ("usual","mark","press","role")}
            assignments = Counter(r["role"] for r in records)
            for r in records:
                for m,c in counts.items():
                    o = r["outcomes"][r["role"] if m == "role" else m]
                    c.update(cases=1, **{k:o[k] for k in ("gf","ga","received","regained")})
            save(OUT/(stage+".json"),dict(totals=counts, assignments=assignments))
            print(stage,counts,assignments,flush=True)
            a,b = counts["role"],counts["usual"]
            if stage != "goals" and not (a["gf"] >= b["gf"] and a["ga"] <= b["ga"] and a["received"] <= b["received"]
                                        and (a["ga"] < b["ga"] or a["received"] < b["received"])):
                save(OUT/"decision.json",dict(stopped=stage))
                return
        save(OUT/"decision.json",dict(ready_for_hosted_test=True))
    finally:
        cache.db.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
