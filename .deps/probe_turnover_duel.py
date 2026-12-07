"""Replay actual own-half turnovers with three short defensive responses from the same snapshot."""
from concurrent.futures import ProcessPoolExecutor
from random import Random
import json
import sys

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match, save
from test_receipt_outlet_matches import GROUPS, STUDY
from turnover_duel import duel, opening

OUT = STUDY.parent.parent / "turnover-duel"
HORIZON = 60
ARMS = ("usual", "press", "cover")


def simulate(env, ids, keys, game, tick, arm, event):
    from football_loop import state
    rows = game["decisions"]
    score = rows[tick]["state"]["score"]
    s = rows[tick]["state"]
    engaged = True
    pressure_ticks = box_ticks = streak = 0
    regain = None
    first_goal = [0, 0]
    live = True
    diverged = False
    for dt in range(HORIZON):
        key = rows[tick+dt]["reply"]
        if arm != "usual" and engaged:
            geometry = duel(s)
            engaged = (dt < 5 and geometry is not None and geometry["carrier"] == event["carrier"] and
                       geometry["active"] == event["active"] and s["score"] == score)
            if engaged and arm == "cover":
                key = geometry["cover"]
            if arm == "press":
                if dt == 0:
                    key = "c"
                elif not engaged and "pressure" in s["sticky"]:
                    key = "C"
        diverged |= key != rows[tick+dt]["reply"]
        raw = env.step(ids[keys[key]])[0][0]
        s = state(raw, game["view"], game["features"])
        pressure_ticks += int("pressure" in s["sticky"])
        if arm == "press" and dt == 0:
            assert "pressure" in s["sticky"], "First native press was not applied"
        if arm == "press" and dt >= 5:
            assert "pressure" not in s["sticky"], "A pressure episode leaked beyond its assigned window"
        if live:
            first_goal = [a-b for a,b in zip(s["score"], score)]
            live = s["mode"] == "normal" and first_goal == [0, 0]
        if live:
            streak = streak+1 if s["possession"][0] == 0 else 0
            if streak >= 5 and regain is None:
                regain = dt+1
            box_ticks += int(s["possession"][0] == 1 and s["ball"][0] < -.68 and abs(s["ball"][1]) < .24)
    if arm == "usual":
        assert s == rows[tick + HORIZON]["state"]
    return dict(regain=regain, box_ticks=box_ticks, gf=s["score"][0]-score[0], ga=s["score"][1]-score[1],
                pressure_ticks=pressure_ticks, diverged=diverged)


def run(job):
    from football_loop import state
    group, path = job
    dest = OUT/group/path.name
    if dest.exists():
        return
    game = load_match(path)
    assert json.loads((path.parent/"settings.json").read_text())["scenario"] == "11_vs_11_hard_stochastic"
    rows = game["decisions"]
    candidates = [(i, event) for i in range(len(rows)-HORIZON) if (event := opening(rows, i))]
    original_count = len(candidates)
    Random(game["seed"] + 48063).shuffle(candidates)
    starts = {}
    for tick, event in candidates:
        if all(abs(tick - other) >= HORIZON for other in starts):
            starts[tick] = event
        if len(starts) == 10:
            break
    records = []
    if starts:
        game["features"] = dict(game["features"], pressure={})
        with simulator_slot():
            env, keys, ids = setup(game, path)
            try:
                raw = env.reset()[0]
                for tick, row in enumerate(rows[:max(starts)+1]):
                    if tick in starts:
                        assert state(raw, game["view"], game["features"]) == row["state"]
                        snapshot = env.get_state()
                        outcomes = {}
                        for arm in ARMS:
                            env.set_state(snapshot)
                            outcomes[arm] = simulate(env, ids, keys, game, tick, arm, starts[tick])
                        records.append(dict(tick=tick, event=starts[tick], outcomes=outcomes))
                        env.set_state(snapshot)
                    raw = env.step(ids[row["action"]])[0][0]
            finally:
                env.close()
    save(dest, dict(seed=game["seed"], eligible=original_count, records=records))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(groups=GROUPS, horizon_ticks=HORIZON, arms=list(ARMS),
        method="Sample up to ten nonoverlapping close turnovers per hard fixture without reading subsequent play. "
        "Replay original, native pressure held up to five ticks, and movement to a point 2.5 m goal-side of their projected carrier. "
        "Stop the intervention on a carrier, assignment or eligibility change. Replay the archived buttons afterward. "
        "Measure five consecutive recovery touches, time capped at six seconds, deep central opponent possession and goals. "
        "Rank on development by secure recoveries, then fewer box ticks, subject to no extra concessions. Confirm separately before a full-match trial."))
    groups = sys.argv[1:] or GROUPS
    jobs = []
    for group in groups:
        (OUT/group).mkdir(exist_ok=True)
        jobs.extend((group,STUDY/group/"usual"/f"match-{seed}.json") for seed in GROUPS[group])
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(run,jobs))
