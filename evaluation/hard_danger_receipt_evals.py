"""Replay defensive choices when another opponent takes control near our goal."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import hypot
from pathlib import Path
from statistics import median

from hard_evals import TRIALS, check, read, signature, verified_game
from hard_receiver_defense_evals import marking
from match_store import save
from shot_preparation import M, metres


WINDOW = 50
ARMS = ("usual", "switch", "controlled_press", "teammate_press")


def openings(states):
    """The trigger uses only observations available up to and including the receipt."""
    previous = None
    last_control = -100
    next_allowed = 0
    for tick, state in enumerate(states):
        score = state["score"]
        if score[1]:
            break
        if state["mode"] != "normal" or (tick and score != states[tick - 1]["score"]):
            previous = None
        if state["mode"] != "normal":
            continue
        team, shirt = state["possession"]
        if team < 0:
            continue
        transfer = (team == 1 and shirt > 0 and previous is not None and previous[0] == 1
                    and shirt != previous[1] and tick - last_control <= 40)
        previous, last_control = (team, shirt), tick
        if not transfer or tick < next_allowed or state["active"] == 0:
            continue
        x, y = metres(state["ball"])
        if hypot(M + x, y) > 25 or abs(y) > 15:
            continue
        yield tick
        next_allowed = tick + WINDOW


def metrics(initial, future):
    streak = 0
    secured = None
    for step, state in enumerate(future, 1):
        if state["mode"] != "normal" or state["score"] != initial["score"]:
            break
        streak = streak + 1 if state["possession"][0] == 0 else 0
        if streak == 3:
            secured = step
            break
    return dict(regain=secured, conceded=future[-1]["score"][1] > initial["score"][1],
                scored=future[-1]["score"][0] > initial["score"][0])


def fixture(args):
    from evaluate_inkling import simulator_slot
    from finish_ground_outlet_matches import setup
    from football_loop import state
    folder, seed, out = args
    path = folder / f"match-{seed}.json"
    game = verified_game(folder, seed)
    dest = out / path.name
    hashes = dict(source=signature(path), evaluator=signature(Path(__file__)), settings=signature(folder/"settings.json"))
    if dest.is_file():
        prior = read(dest)
        if prior["hashes"] == hashes:
            return prior
    rows = game["decisions"]
    states = [r["state"] for r in rows] + [game["final_state"]]
    ticks = list(openings(states))
    full = {t for t in ticks if t + WINDOW < len(states)}
    features = dict(game["features"], pressure=True)
    events = []
    if full:
        with simulator_slot():
            env, keys, ids = setup(dict(game, features=features), path)
            try:
                raw = env.reset()[0]
                for t in range(max(full) + 1):
                    if t in full:
                        start = states[t]
                        check(state(raw, game["view"], features) == start, "Different native opening")
                        snapshot = env.get_state()
                        arms = {}
                        for arm in ARMS:
                            buttons = [r["reply"] for r in rows[t:t+WINDOW]]
                            if arm == "switch":
                                buttons[0] = "w"
                            if arm in ("controlled_press", "teammate_press"):
                                buttons[0] = "c" if arm == "controlled_press" else "b"
                                buttons[4] = buttons[0].upper()
                            traces = []
                            for _ in range(2 if arm != "usual" else 1):
                                env.set_state(snapshot)
                                traces.append([state(env.step(ids[keys[key]])[0][0], game["view"], features)
                                               for key in buttons])
                            reference = states[t+1:t+WINDOW+1] if arm == "usual" else traces[0]
                            check(traces[-1] == reference, f"Native {arm} replay differs at {seed}/{t}")
                            arms[arm] = metrics(start, traces[-1])
                        receiver = start["possession"][1]
                        events.append(dict(tick=t, score=start["score"], receiver=receiver,
                                           marking=marking(start, receiver), arms=arms))
                        env.set_state(snapshot)
                    raw = env.step(ids[rows[t]["action"]])[0][0]
            finally:
                env.close()
    result = dict(seed=seed, hashes=hashes, events=events, censored=len(ticks)-len(full))
    save(dest, result)
    return result


def summarize(events):
    report = {}
    for arm in ARMS:
        count = Counter()
        times = []
        for event in events:
            base, act = (event["arms"][k] for k in ("usual", arm))
            count.update(conceded=int(act["conceded"]), scored=int(act["scored"]),
                         goals_prevented=base["conceded"] and not act["conceded"],
                         goals_introduced=act["conceded"] and not base["conceded"])
            if act["regain"] is not None:
                times.append(act["regain"] / 10)
        report[arm] = dict(count, secure_regains=len(times), median_seconds_if_regained=median(times) if times else None)
    return dict(receipts=len(events), arms=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=TRIALS/"protect-clean-lead-v1")
    parser.add_argument("--arm", choices=("current", "challenger"), default="challenger")
    args = parser.parse_args()
    out = args.study / "danger-receipts" / args.arm
    out.mkdir(parents=True, exist_ok=True)
    blocks = read(args.study/"design.json")["screen"]
    sources = [(args.study/f"screen-{i}"/args.arm, seed, out)
               for i, block in enumerate(blocks, 1) for seed in block]
    check(len({seed for _, seed, _ in sources}) == len(sources), "Duplicate fixture")
    with ProcessPoolExecutor(2) as pool:
        matches = list(pool.map(fixture, sources))
    events = [r for m in matches for r in m["events"]]
    slices = {"all": events, "lane covered": [r for r in events if r["marking"]["screened"]],
              "lane open": [r for r in events if not r["marking"]["screened"]]}
    result = dict(matches=len(matches), matches_with_receipts=sum(bool(m["events"]) for m in matches),
                  censored=sum(m["censored"] for m in matches), groups={k:summarize(v) for k,v in slices.items()})
    save(out/"summary.json", result)
    print(out, result["groups"]["all"], flush=True)


if __name__ == "__main__":
    main()
