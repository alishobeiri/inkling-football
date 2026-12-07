"""Measure who covers the shooting lane when an opponent carries towards our box."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from hard_danger_receipt_evals import metrics
from hard_evals import TRIALS, check, read, signature, verified_game
from hard_event_metrics import screened
from match_store import save


PARENT = TRIALS / "defender-trailing-ball-v1"
DEFAULT_ALERTS = PARENT / "first-control-in-our-box" / "alert-coverage.json"
DEFAULT_FIXTURES = PARENT / "full-matches-fresh-regain-shot-census" / "design.json"
WINDOW = 50


def lane_cover(state, carrier):
    defenders = [shirt for shirt, on in enumerate(state["ours_active"])
                 if shirt and on and screened(state, shirt, carrier)]
    if state["active"] in defenders:
        return "controlled defender"
    return "teammate only" if defenders else "no outfielder"


def evaluate_alert(states, tick):
    start = states[tick]
    check(start["possession"][0] == 1 and start["mode"] == "normal", "Wrong starting carrier")
    if tick + WINDOW >= len(states):
        return None
    carrier = start["possession"][1]
    future = states[tick + 1:tick + WINDOW + 1]
    counts = metrics(start, future)
    same_runner = True
    screen_half_second = None
    attack_continues = True
    goal_before_recovery = False
    for step, state in enumerate(future, 1):
        if state["score"] != start["score"]:
            goal_before_recovery = attack_continues and state["score"][1] > start["score"][1]
            break
        if state["mode"] != "normal":
            break
        side, shirt = state["possession"]
        if side == 0:
            attack_continues = False
        if side >= 0 and (side != 1 or shirt != carrier):
            same_runner = False
        if step == 5 and same_runner and side == 1:
            screen_half_second = lane_cover(state, carrier)
    return dict(tick=tick, carrier=carrier, defender=start["active"], cover=lane_cover(start, carrier),
                cover_at_half_second=screen_half_second, lost_clean_sheet_on_attack=goal_before_recovery,
                stable_recovery_tick=counts["regain"])


def inspect_match(job):
    path, game_alerts = job
    check(signature(path) == game_alerts["trace_sha256"], "Warnings refer to a different match trace")
    game = verified_game(path.parent, game_alerts["seed"])
    states = [row["state"] for row in game["decisions"]] + [game["final_state"]]
    ticks = [offer["tick"] for offer in game_alerts["offers"]]
    check(sorted(set(ticks)) == ticks, "Repeated or unordered warning")
    cases = []
    for offer in game_alerts["offers"]:
        tick = offer["tick"]
        check(states[tick]["possession"] == [1, offer["shirt"]], "Warning disagrees with original match")
        case = evaluate_alert(states, tick)
        if case is not None:
            cases.append(case)
    return dict(seed=game["seed"], cases=cases, excluded_short_followup=len(ticks)-len(cases))


def summarize(games):
    groups = {}
    for game in games:
        for case in game["cases"]:
            for name in (case["cover"], "all"):
                counts = groups.setdefault(name, Counter())
                half = case["cover_at_half_second"]
                counts.update(alerts=1, same_carrier_half_second=int(half is not None),
                              screened_half_second=int(half in ("controlled defender", "teammate only")),
                              regains=int(case["stable_recovery_tick"] is not None),
                              conceded_on_attack=int(case["lost_clean_sheet_on_attack"]))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alerts", type=Path, default=DEFAULT_ALERTS)
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    paths = [Path(p) for p in read(args.fixtures)["fixtures"]]
    by_seed = {int(path.stem.removeprefix("match-")):path for path in paths}
    report = read(args.alerts)
    check(report.get("source") == signature(args.fixtures), "Regenerate the warnings for this fixture manifest")
    alerts = report["games"]
    check(len(alerts) == len(paths) == len(by_seed) and set(by_seed) == {g["seed"] for g in alerts},
          "Warnings and verified fixtures must cover the same games")
    with ProcessPoolExecutor(3) as pool:
        games = list(pool.map(inspect_match, [(by_seed[g["seed"]], g) for g in alerts]))
    groups = summarize(games)
    save(args.out or args.alerts.with_name("shooting-lane-cover.json"),
         dict(fixtures=signature(args.fixtures), alerts=signature(args.alerts), matches=len(games),
              excluded_short_followup=sum(g["excluded_short_followup"] for g in games), groups=groups, games=games))
    print(groups)


if __name__ == "__main__":
    main()
