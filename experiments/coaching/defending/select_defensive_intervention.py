"""Fit a small defensive decision rule and evaluate it on separate native matches."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from match_store import save


def cases(folder, seeds):
    return [(seed, case) for seed in seeds
            for case in json.loads((folder / f"seed-{seed}.json").read_text())["cases"]]


def advantage(case, key):
    scored, conceded = case["outcomes"][key]["score"]
    base_scored, base_conceded = case["outcomes"]["base"]["score"]
    return scored - base_scored - conceded + base_conceded


def best_button(rows, buttons):
    totals = {key: sum(advantage(case, key) for _, case in rows) for key in buttons}
    key = max(buttons, key=totals.get)
    if totals[key] < 3:
        return {"button": "base"}, 0
    return {"button": key}, totals[key]


def fit(rows, buttons, depth):
    leaf, gain = best_button(rows, buttons)
    if depth == 0 or len(rows) < 48:
        return leaf
    best = None
    for field in rows[0][1]["facts"]:
        values = sorted(case["facts"][field] for _, case in rows)
        for threshold in sorted(set(statistics.quantiles(values, n=4, method="inclusive"))):
            left = [r for r in rows if r[1]["facts"][field] <= threshold]
            right = [r for r in rows if r[1]["facts"][field] > threshold]
            if min(len(left), len(right)) < 24:
                continue
            score = sum(best_button(group, buttons)[1] for group in (left, right))
            if score >= gain + 3 and (best is None or score > best[0]):
                best = score, field, threshold, left, right
    if best is None:
        return leaf
    _, field, threshold, left, right = best
    return {"field": field, "threshold": threshold, "left": fit(left, buttons, depth - 1),
            "right": fit(right, buttons, depth - 1)}


def choose(rule, facts):
    while "button" not in rule:
        rule = rule["left" if facts[rule["field"]] <= rule["threshold"] else "right"]
    return rule["button"]


def evaluate(rows, rule):
    buttons = Counter()
    baseline = Counter()
    selected = Counter()
    by_seed = Counter()
    for seed, case in rows:
        key = choose(rule, case["facts"])
        buttons[key] += 1
        for counts, button in ((baseline, "base"), (selected, key)):
            scored, conceded = case["outcomes"][button]["score"]
            counts["goals_scored"] += scored - case["score"][0]
            counts["goals_conceded"] += conceded - case["score"][1]
            counts["recoveries"] += case["outcomes"][button]["recovered"] is not None
        by_seed[seed] += advantage(case, key)
    return dict(positions=len(rows), decisions=dict(buttons), baseline=dict(baseline), selected=dict(selected),
                improved_games=sum(x > 0 for x in by_seed.values()), worsened_games=sum(x < 0 for x in by_seed.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    design = json.loads((folder / "design.json").read_text())
    assert set(design["training"]).isdisjoint(design["validation"])
    train = cases(folder, design["training"])
    rule = fit(train, design["actions"], depth=2)
    validation = cases(folder, design["validation"])
    report = dict(rule=rule, training=evaluate(train, rule), validation=evaluate(validation, rule),
                  horizon_native_ticks=design["duration"],
                  totals="Summed across local counterfactual windows, some of which overlap.")
    save(folder / "frozen-rule-evaluation.json", report)
    print(json.dumps(report, indent=2))
