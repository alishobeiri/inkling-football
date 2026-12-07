"""Rewind the first competing movement after Inkling chose how to meet the ball."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match, save
from play_first_touch_context import CONFIRM, GROUPS, OUT as PREVIOUS
from short_pass_projection import UNIT
from test_contact_refresh import OUT as STUDY

OUT = STUDY / "direction-memory"
SPAN = 60
ARMS = ("recorded", "one_tick", "through_contact")


def openings(game):
    rows = game["decisions"]
    cases = {}
    counts = Counter()
    for i, row in enumerate(rows[:-SPAN-4]):
        tag = row.get("lead_contact")
        if not tag or row["reply"] == tag["original"]:
            continue
        counts["revised_heading"] += 1
        s = row["state"]
        for j in range(i+1, i+5):
            nxt = rows[j]
            z = nxt["state"]
            if z["mode"] != "normal" or z["active"] != s["active"] or z["score"] != s["score"]:
                break
            if z["possession"][0] == 0 and z["possession"][1] != s["active"]:
                break
            key = nxt["reply"]
            if key in UNIT and key != row["reply"]:
                counts["redirected_within_four"] += 1
                if not cases or j-max(cases) >= SPAN:
                    cases[j] = dict(seed=game["seed"], tick=j, age=j-i, shirt=s["active"], direction=row["reply"],
                                    alternative=key, phase=z["possession"][0])
                break
            if key not in UNIT and nxt["action"] not in ("idle", "sprint", "release_sprint"):
                break
    return cases, counts


def branch(env, raw, ids, keys, game, case, mode):
    before = game["decisions"][case["tick"]]["state"]["score"]
    eligible = True
    held = received = danger = released = False
    last = own = changed = 0
    for j in range(SPAN):
        action = game["decisions"][case["tick"]+j]["reply"]
        eligible = (eligible and int(raw["active"]) == case["shirt"] and int(raw["game_mode"]) == 0
                    and list(raw["score"]) == before and action in UNIT
                    and (int(raw["ball_owned_team"]) != 0 or int(raw["ball_owned_player"]) == case["shirt"]))
        if eligible and (mode == "one_tick" and j == 0 or mode == "through_contact" and j < 3):
            changed += action != case["direction"]
            action = case["direction"]
        raw = env.step(ids[keys[action]])[0][0]
        if list(raw["score"]) != before or int(raw["game_mode"]) != 0:
            released = True
        if not released and j < 30:
            side = int(raw["ball_owned_team"])
            if side == 0:
                own += 1
                if int(raw["ball_owned_player"]) == case["shirt"]:
                    received = True
            last = last+1 if side == 0 else 0
            held |= last >= 5
            danger |= side == 1 and raw["ball"][0] < -.68 and abs(raw["ball"][1]) < .24
    return dict(received=int(received), held=int(held), own_ticks=own, danger=int(danger),
                gf=int(raw["score"][0])-before[0], ga=int(raw["score"][1])-before[1], changed=changed), raw


def one(job):
    from football_loop import state
    path, dest = job
    if dest.exists():
        return json.loads(dest.read_text())
    g = load_match(path)
    cases, counts = openings(g)
    rows = g["decisions"]
    records = []
    if cases:
        with simulator_slot():
            env, keys, ids = setup(g, path)
            try:
                raw = env.reset()[0]
                for tick, row in enumerate(rows[:max(cases)+1]):
                    if tick in cases:
                        assert state(raw, g["view"], g["features"]) == row["state"]
                        snap = env.get_state()
                        start = raw
                        case = cases[tick]
                        results = {}
                        for mode in ARMS:
                            env.set_state(snap)
                            results[mode], end = branch(env, start, ids, keys, g, case, mode)
                            if mode == "recorded":
                                assert state(end, g["view"], g["features"]) == rows[tick+SPAN]["state"]
                        records.append(dict(**case, outcomes=results))
                        env.set_state(snap)
                    raw = env.step(ids[row["action"]])[0][0]
            finally:
                env.close()
    result = dict(seed=g["seed"], counts=counts, records=records)
    save(dest, result)
    return result


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    frozen_json(OUT / "design.json", dict(groups={"exploration": GROUPS, "holdout": CONFIRM},
        method="When Inkling revises its approach and then requests a competing move within four ticks with the same controlled player, restore that exact second decision. Compare the recorded movement, one extra tick of the previous heading, and up to three extra ticks while successive actions are directions. Allow other buttons, switches, score changes and teammate takeovers to end the intervention. Keep subsequent recorded buttons fixed. Check outcomes with a six-second horizon and measure secure possession over the first three seconds. Admit an action-memory context to a live test only if on both sets it increases secure possession and never increases goals allowed or deep central opponent possession."))
    reports = {}
    for label, groups in (("exploration", GROUPS), ("holdout", CONFIRM)):
        (OUT / label).mkdir(exist_ok=True)
        jobs = [(PREVIOUS / group / "coached" / f"match-{seed}.json", OUT / label / f"match-{seed}.json")
                for group, seeds in groups.items() for seed in seeds]
        with ProcessPoolExecutor(max_workers=2) as pool:
            games = list(pool.map(one, jobs))
        recs = [r for g in games for r in g["records"]]
        totals = {m: sum((Counter(r["outcomes"][m]) for r in recs), Counter()) for m in ARMS}
        reports[label] = dict(counts=sum((Counter(g["counts"]) for g in games), Counter()), branches=len(recs), totals=totals)
        print(label, json.dumps(reports[label]), flush=True)
    passed = []
    for arm in ARMS[1:]:
        if all(s["totals"][arm]["held"] > s["totals"]["recorded"]["held"] and
               s["totals"][arm]["ga"] <= s["totals"]["recorded"]["ga"] and
               s["totals"][arm]["danger"] <= s["totals"]["recorded"]["danger"] for s in reports.values()):
            passed.append(arm)
    save(OUT / "report.json", dict(groups=reports, eligible=passed))
    print("eligible", passed, flush=True)


if __name__ == "__main__":
    main()
