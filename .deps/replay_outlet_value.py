"""Measure ten seconds of play for every previously tested short outlet from a shared state."""
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

from audit_short_pass_aim import observer, read_kick
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT
from evaluate_inkling import DecisionCache, simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match, save
from protect_lead_pass import decide
from replay_passing_targets import OUT as SOURCE, paths as field_paths
from offside_attempt import initial_request
from outlet_value import options, route_features
from sampling_protocol import policy_id

OUT = SOURCE / "outlet-value"
HORIZON = 100


def paths(stage):
    if stage == "keeper_focal":
        return field_paths("focal")
    if stage.startswith("keeper_"):
        root = SOURCE/"full-matches"
        folders = ([root/"development/medium/ranked", root/"confirmation/medium/ranked"]
                   if stage == "keeper_train" else [root/"onward-support/confirmation/medium/next"])
        return [p for folder in folders for p in sorted(folder.glob("match-*.json"))]
    return field_paths(stage)


def outcomes(states, touches):
    initial = states[0]
    shot_ticks = {int(t[1]): int(t[3]) for t in touches if t[0] == "T" and t[5:7] == ["8", "0"]}
    lost = advanced = False
    gained = 0
    for age, (before, after) in enumerate(zip(states, states[1:])):
        if shot_ticks.get(age) == 0 or after["score"][0] > initial["score"][0]:
            break
        if shot_ticks.get(age) == 1 or after["score"][1] > initial["score"][1] or after["possession"][0] == 1:
            lost = True
            break
        if after["mode"] != "normal":
            break
        gained = gained + 1 if (after["possession"][0] == 0 and
                                 (after["ball"][0] - initial["ball"][0]) * 54.4 >= 10) else 0
        advanced |= gained >= 3
    final = states[-1]
    return dict(score=int(final["score"][0] > initial["score"][0]),
                concede=int(final["score"][1] > initial["score"][1]), lose=int(lost), progress=int(advanced))


def engine(path, stage):
    api = observer()
    from football_loop import state
    game = load_match(path)
    rows = game["decisions"]
    if stage == "keeper_focal":
        from test_keeper_passing_lanes import source_rows
        _, prefix = source_rows(path, "focal")
        rows = prefix[:533] + rows[533:]
    if stage.startswith("keeper_"):
        records = []
        for i, row in enumerate(rows[:-HORIZON]):
            s = row["state"]
            if s["active"] or row.get("reply") not in ("p","h","l") or not initial_request(rows, i):
                continue
            if stage == "keeper_focal" and i != 532:
                continue
            opts = options(s)
            if len(opts) >= 2:
                records.append(dict(event=dict(tick=i), arms=opts))
                break
    else:
        records = json.loads((SOURCE/stage/path.name.replace("match-", "seed-")).read_text())["records"]
    starts = {r["event"]["tick"]: r for r in records if r["event"]["tick"] + HORIZON <= len(rows)}
    checkpoint = (path.parent/"sampler-checkpoint.txt").read_text().strip()
    db = sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro", uri=True)
    @lru_cache(maxsize=8192)
    def lookup(system, text):
        hit = db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",
                         (policy_id(checkpoint, system), text)).fetchone()
        if hit:
            return json.loads(hit[0])["key"]
        print(json.dumps([system, text]), flush=True)
        return json.loads(input())

    def choose(pair):
        return lookup(pair[0]["content"], pair[1]["content"])

    measured = []
    with TemporaryDirectory() as temp, simulator_slot():
        env, keys, ids = setup(game, path)
        trace = Path(temp)/"touches"
        try:
            raw = env.reset()[0]
            for i in range(max(starts, default=-1) + 1):
                if i in starts:
                    initial = state(raw, 12, game["features"])
                    assert initial == rows[i]["state"]
                    snap = env.get_state()
                    result = []
                    for branch in starts[i]["arms"]:
                        env.set_state(snap)
                        history = rows[:i].copy()
                        states = [initial]
                        assert api.football_audit_open(bytes(trace)) == 0
                        for age in range(HORIZON):
                            history.append(dict(frame=i+age, state=states[-1]))
                            forced = branch.get("buttons", "")
                            if stage.startswith("keeper_") and age == 0:
                                manual = True
                            if stage.startswith("keeper_"):
                                here = states[-1]
                                manual = manual and here["active"] == 0 and here["possession"] == [0,0] and here["mode"] == "normal" and age < 16
                            else:
                                manual = False
                            if manual:
                                key = "p" if age == 1 else branch["aim"]
                            elif age < len(forced):
                                key = forced[age]
                            elif "passing_target_comparison" in game["features"]:
                                from passing_target_comparison import decide as choose_ranked
                                key = choose_ranked(dict(game, decisions=history), i+age, choose)
                            else:
                                key = decide(dict(game, decisions=history), i+age, choose)
                            history[-1].update(reply=key, action=keys[key])
                            api.football_audit_step(i+age)
                            states.append(state(env.step(ids[keys[key]])[0][0], 12, game["features"]))
                            if states[-1]["score"] != initial["score"]:
                                break
                        api.football_audit_open(None)
                        if branch.get("kick"):
                            assert read_kick(trace, initial["active"]) == branch["kick"]
                        touches = [line.split() for line in trace.read_text().splitlines()]
                        for t in touches:
                            t[1] = str(int(t[1])-i)
                        entry = dict(shirt=branch["shirt"], aim=branch["aim"], **outcomes(states, touches))
                        if stage.startswith("keeper_"):
                            entry["features"] = route_features(initial, branch)
                        result.append(entry)
                    measured.append(dict(seed=game["seed"], tick=i, arms=result))
                    env.set_state(snap)
                raw = env.step(ids[rows[i]["action"]])[0][0]
        finally:
            env.close()
            api.football_audit_open(None)
            db.close()
    save(OUT/stage/path.name.replace("match-", "seed-"), dict(records=measured))


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json", dict(
        horizon_ticks=HORIZON, training=["training_early","training_later"], tuning=["development"],
        held_out=["confirmation","test_new"], score="100 times the predicted probability we score first minus the probability they score first in the next 10 simulator seconds. Rank the eligible directional short passes descending. Learn the effect of a turnover and controlled progression from outcomes.",
        loss="Opponent controls or shoots before our first shot or the first stoppage, within ten seconds.",
        progress="Our side controls the ball at least ten metres farther upfield for three consecutive observations before the first loss, shot or stoppage.",
        experiment="Replay every existing matched short outlet from its original state, copy its verified first actions, then resume the same hosted player through the first goal or 100 ticks. Exclude incomplete end-of-match windows."))
    files = paths(stage)
    cache = DecisionCache(CACHE, "", (files[0].parent/"sampler-checkpoint.txt").read_text().strip())
    try:
        records = collect(files, stage, cache, OUT, __file__)
    finally:
        cache.db.close()
    print(stage, len(records), sum(len(r["arms"]) for r in records), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--engine":
        engine(Path(sys.argv[2]), sys.argv[3])
    else:
        for stage in sys.argv[1:]:
            run(stage)
