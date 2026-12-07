"""Measure which own-half possession losses precede the first goal conceded in the paired fixtures."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from time import sleep

from learn_hard_defensive_examples import OUT
from match_store import load_match, save
from play_crowded_warning import read
from play_hard_defensive_examples import OUT as FIRST
from replicate_hard_recovery import OUT as REPEAT
from review_loft_concessions import origin


def match(path):
    game = load_match(path)
    rows = game["decisions"] + [dict(state=game["final_state"])]
    assert len(rows) == 3002 and game["finished"]
    first_goal = next((i for i, r in enumerate(rows) if r["state"]["score"][1]), None)
    goal_origin = origin(rows, first_goal) if first_goal else {}
    opportunities = {}
    previous = None
    spell = None
    for i, row in enumerate(rows[:first_goal]):
        state = row["state"]
        if state["mode"] != "normal" or (i and state["score"] != rows[i-1]["state"]["score"]):
            previous = spell = None
        if state["mode"] != "normal":
            continue
        side, shirt = state["possession"]
        if side < 0:
            continue
        if side == 0:
            if shirt == 0 and state["active"] != 0 and state["ball"][0] < -.89:
                continue
            if spell is None:
                spell = dict(start=i, from_opponent=previous == 1, owned=0,
                             controlled=0, shirts=set())
            spell["last"] = i
            spell["owned"] += 1
            spell["controlled"] += state["active"] == shirt
            spell["shirts"].add(shirt)
        elif spell is not None:
            last = spell["last"]
            if rows[last]["state"]["ball"][0] < 0:
                category = "other_own_half_turnover"
                if spell["from_opponent"]:
                    category = "regain_lost_within_2s" if i-spell["start"] <= 20 else "regain_lost_later"
                opportunities[last] = dict(kind=category,
                    at_most_two_owned_ticks=spell["owned"] <= 2,
                    any_controlled=bool(spell["controlled"]), multiple_shirts=len(spell["shirts"]) > 1,
                    owned_ticks=spell["owned"], opponent_tick=i)
            spell = None
        previous = side
    counters = defaultdict(Counter)
    for tick, event in opportunities.items():
        direct = goal_origin.get("kind") == "own_half_turnover" and goal_origin["tick"] == tick
        for category in ("all", event["kind"],
                         "owned_at_most_two_ticks" if event["at_most_two_owned_ticks"] else "owned_three_plus_ticks",
                         "directly_controlled" if event["any_controlled"] else "no_controlled_touch"):
            counters[category].update(turnovers=1, first_goals=int(direct))
    trace = None
    if first_goal:
        trace = dict(seed=game["seed"], goal_tick=first_goal, origin=goal_origin,
                     turnover=opportunities.get(goal_origin["tick"]) if goal_origin["kind"]=="own_half_turnover" else None)
    return dict(seed=game["seed"], first_goal=trace, risk=counters)


def main():
    report = {}
    for label, root, group in (("screen", FIRST, "first"), ("repeat_a", REPEAT, "first"), ("repeat_b", REPEAT, "second")):
        arms = {}
        for arm in ("current", "factual"):
            folders = [root / f"{group}-{j}" / arm for j in (1, 2)]
            # A stage can be queued behind a full batch of hosted matches.
            for folder in folders:
                while not (folder / "verified-decisions.json").is_file():
                    sleep(5)
                assert read(folder / "settings.json")["scenario"] == "11_vs_11_hard_stochastic"
            paths = [p for folder in folders for p in sorted(folder.glob("match-*.json"))]
            assert len(paths) == 40
            with ProcessPoolExecutor(2) as pool:
                games = list(pool.map(match, paths))
            traces = [v["first_goal"] for v in games if v["first_goal"]]
            counts = defaultdict(Counter)
            for v in games:
                for kind, pair in v["risk"].items():
                    counts[kind].update(pair)
            origins = Counter(z["origin"]["kind"] for z in traces)
            direct = sum(v["turnover"] is not None for v in traces)
            assert direct == counts["all"]["first_goals"] <= origins["own_half_turnover"]
            arms[arm] = dict(fixtures=len(games), first_goals=len(traces), origins=origins, risk=counts,
                             own_half_without_subsequent_observed_opponent=origins["own_half_turnover"]-direct,
                             traces=traces)
        report[label] = arms
        save(OUT / ("first-concessions-" + label + ".json"), arms)
        print(label, {k:(v["origins"],v["risk"].get("regain_lost_within_2s")) for k,v in arms.items()}, flush=True)
    save(OUT / "first-concession-risk.json", report)


if __name__ == "__main__":
    main()
