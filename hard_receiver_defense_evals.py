"""Measure how much time our defense has when an opponent receives in our third."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
from statistics import median

from hard_evals import TRIALS, check, read, signature, verified_game
from hard_event_metrics import PASS, screened
from match_store import save
from shot_preparation import metres


def marking(state, receiver):
    target = metres(state["theirs"][receiver])
    players = [i for i, available in enumerate(state["ours_active"]) if i and available]
    nearest = min(players, key=lambda i: dist(metres(state["ours"][i]), target))
    active = state["active"]
    return {
        "controlled": active,
        "nearest_outfielder": nearest,
        "nearest_metres": round(dist(metres(state["ours"][nearest]), target), 2),
        "controlled_metres": round(dist(metres(state["ours"][active]), target), 2),
        "screened": any(screened(state, i, receiver) for i in players),
    }


def receptions(states, contacts):
    kicks = [e for e in contacts if e["type"] == "kicked" and e["action"] in PASS | {"shot", "header"}]
    result = []
    for index, kick in enumerate(kicks):
        start = kick["tick"]
        if kick["team"] != 1 or kick["action"] not in PASS or states[start]["mode"] != "normal":
            continue
        # Reserve the same observation time for every pass, including time for a shot to reach goal.
        if start + 95 >= len(states):
            continue
        next_kick = kicks[index + 1] if index + 1 < len(kicks) else None
        limit = min(start + 80, next_kick["tick"]) if next_kick else start + 80
        initial_score = states[start]["score"]
        for tick in range(start + 1, limit + 1):
            state = states[tick]
            team, receiver = state["possession"]
            if state["mode"] != "normal" or state["score"] != initial_score or team == 0:
                break
            if team != 1 or receiver == kick["shirt"]:
                continue
            if state["ball"][0] > -1/3:
                break
            shot = None
            goal = None
            if (next_kick and next_kick["team"] == 1 and next_kick["shirt"] == receiver
                    and next_kick["action"] == "shot" and next_kick["tick"] <= start + 80):
                candidate = next_kick["tick"]
                if all(s["score"] == initial_score and s["mode"] == "normal" and
                       (s["possession"][0] < 0 or s["possession"] == [1, receiver])
                       for s in states[tick:candidate + 1]):
                    shot = candidate
                    stop = shot + 15
                    if index + 2 < len(kicks):
                        stop = min(stop, kicks[index + 2]["tick"])
                    goal = next((t for t in range(shot + 1, stop + 1)
                                 if states[t]["score"][1] > initial_score[1]), None)
            result.append(dict(kick=start, receipt=tick, shot=shot, goal=goal, receiver=receiver,
                               passer=kick["shirt"], pass_type=kick["action"],
                               at_kick=marking(states[start], receiver), at_receipt=marking(state, receiver)))
            break
    return result


def fixture(args):
    from attribute_native_offside_touches import FUNCTION, TOUCH, replay_touches

    folder, seed, output = args
    path = folder / f"match-{seed}.json"
    game = verified_game(folder, seed)
    hashes = dict(match=signature(path), settings=signature(folder/"settings.json"), evaluator=signature(Path(__file__)))
    dest = output / f"match-{seed}.json"
    if dest.is_file():
        cached = read(dest)
        if cached.get("hashes") == hashes:
            return cached
    states = [d["state"] for d in game["decisions"]] + [game["final_state"]]
    contacts = []
    for line in replay_touches(path, game, set(range(len(states))), True):
        tag, *rest = line.split()
        if tag == "T":
            tick, _, team, shirt, action, kind = map(int, rest)
            if tick >= 0:
                contacts.append(dict(tick=tick, team=team, shirt=shirt, action=FUNCTION[action], type=TOUCH[kind]))
    record = dict(seed=seed, hashes=hashes, goals_against=game["score"][1], receptions=receptions(states, contacts))
    save(dest, record)
    return record


def summarize(rows):
    shots = [r for r in rows if r["shot"] is not None]
    intervals = [r["shot"] - r["receipt"] for r in shots]
    return dict(receipts=len(rows), shots=len(shots), goals=sum(r["goal"] is not None for r in shots),
                shots_within_one_second=sum(n <= 10 for n in intervals),
                median_seconds_to_shot=median(intervals)/10 if intervals else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=TRIALS/"defender-trailing-ball-v1")
    parser.add_argument("--arm", choices=("current", "challenger"), default="current")
    args = parser.parse_args()
    out = args.study / "receiver-defense" / args.arm
    out.mkdir(parents=True, exist_ok=True)
    seeds = read(args.study/"design.json")["screen"]
    sources = [(args.study / f"screen-{i}" / args.arm, seed, out) for i, block in enumerate(seeds, 1) for seed in block]
    check(len({seed for _, seed, _ in sources}) == len(sources), "Duplicate match seed")
    with ProcessPoolExecutor(max_workers=3) as pool:
        matches = list(pool.map(fixture, sources))
    rows = [r for m in matches for r in m["receptions"]]
    splits = {"All receivers": rows, "Opponent #9": [r for r in rows if r["receiver"] == 9],
              "Other receivers": [r for r in rows if r["receiver"] != 9]}
    for label, predicate in [
        ("Shooting lane covered", lambda m: m["screened"]),
        ("Shooting lane open", lambda m: not m["screened"]),
        ("Nearest outfielder controlled", lambda m: m["controlled"] == m["nearest_outfielder"]),
        ("Another outfielder nearer", lambda m: m["controlled"] != m["nearest_outfielder"]),
    ]:
        splits[label] = [r for r in rows if predicate(r["at_receipt"])]
    totals = {label: summarize(group) for label, group in splits.items()}
    save(out/"summary.json", dict(matches=len(matches), goals_against=sum(m["goals_against"] for m in matches),
                                  groups=totals))
    print(out, totals, flush=True)


if __name__ == "__main__":
    main()
