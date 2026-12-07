"""Fork a single native switch during the flight of completed opponent passes."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_evals import TRIALS, check, read, signature, verified_game
from hard_receiver_defense_evals import marking
from match_store import save


def fixture(args):
    from football_loop import state

    source, seed, receipts, dest = args
    game = verified_game(source, seed)
    path = source / f"match-{seed}.json"
    data = read(receipts / path.name)
    check(data["hashes"]["match"] == signature(path), "Receipts came from a different match")
    proof = dict(receipts=signature(receipts/path.name), evaluator=signature(Path(__file__)))
    output = dest / path.name
    if output.exists() and (previous := read(output))["proof"] == proof:
        return previous
    cases = {r["kick"] + 1: r for r in data["receptions"] if r["kick"] + 1 < r["receipt"]}
    rows, fs = game["decisions"], game["features"]
    events = []
    with simulator_slot():
        env, keys, ids = setup(game, path)
        try:
            raw = env.reset()[0]
            for tick, row in enumerate(rows):
                observed = row["state"]
                check(state(raw, 12, fs) == observed, "Archived trajectory diverged")
                if tick in cases and observed["possession"][0] == -1 and observed["active"] > 0:
                    case = cases[tick]
                    receiver = case["receiver"]
                    snap = env.get_state()
                    requested = state(env.step(ids[keys["w"]])[0][0], 12, fs)
                    env.set_state(snap)
                    check(state(env.step(ids[keys["w"]])[0][0], 12, fs) == requested, "Switch fork diverged")
                    env.set_state(snap)
                    original = rows[tick + 1]["state"]
                    before = marking(observed, receiver)
                    usual = marking(original, receiver)
                    switch = marking(requested, receiver)
                    events.append(dict(tick=tick, receiver=receiver, original_button=row["reply"],
                                       before=before, usual=usual, switch=switch,
                                       original_shot=case["shot"], original_goal=case["goal"]))
                raw = env.step(ids[row["action"]])[0][0]
            check(state(raw, 12, fs) == game["final_state"], "Full-time state diverged")
        finally:
            env.close()
    record = dict(seed=seed, proof=proof, events=events)
    save(output, record)
    return record


def counts(events):
    return dict(cases=len(events),
                usual_selected_nearest=sum(r["usual"]["controlled"] == r["before"]["nearest_outfielder"] for r in events),
                switch_selected_nearest=sum(r["switch"]["controlled"] == r["before"]["nearest_outfielder"] for r in events),
                request_changed_shirt=sum(r["switch"]["controlled"] != r["before"]["controlled"] for r in events),
                different_from_original=sum(r["switch"]["controlled"] != r["usual"]["controlled"] for r in events),
                median_gap_change_metres=round(median(r["switch"]["controlled_metres"] - r["usual"]["controlled_metres"]
                                                      for r in events), 2) if events else None)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=TRIALS/"defender-trailing-ball-v1")
    parser.add_argument("--arm", choices=("current", "challenger"), default="current")
    args = parser.parse_args()
    receipts = args.study/"receiver-defense"/args.arm
    dest = receipts/"switch-at-release"
    dest.mkdir(exist_ok=True)
    blocks = read(args.study/"design.json")["screen"]
    sources = [(args.study/f"screen-{i}"/args.arm, seed, receipts, dest)
               for i, seeds in enumerate(blocks, 1) for seed in seeds]
    with ProcessPoolExecutor(max_workers=3) as pool:
        events = [event for record in pool.map(fixture, sources) for event in record["events"]]
    groups = {"All eligible flights": counts(events)}
    for already, label in ((False, "Another outfielder was nearer"), (True, "Already controlling the nearest")):
        group = [r for r in events if (r["before"]["controlled"] == r["before"]["nearest_outfielder"]) == already]
        groups[label] = counts(group)
    result = dict(matches=len(sources), original_switches=sum(r["original_button"] == "w" for r in events), groups=groups)
    save(dest/"summary.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
