"""Paired event-level benefits and costs of changing the pass at a Hard free kick."""
import argparse
from collections import Counter
from pathlib import Path
from random import Random
from statistics import median

from hard_decision_opportunities import SOURCE
from hard_evals import check, read
from match_store import save


ROOT = SOURCE / "free-kick-receivers/ground-or-lob/reacting-receiver"
METRICS = ("secured", "lost_before_secured", "scored", "conceded")


def transitions(events, original, candidate):
    counts = {k: Counter() for k in METRICS}
    for event in events:
        for key in METRICS:
            a, b = event[original][key], event[candidate][key]
            counts[key]["original"] += a
            counts[key]["candidate"] += b
            counts[key]["added"] += max(0, b - a)
            counts[key]["removed"] += max(0, a - b)
    return counts


def football_value(arm):
    return (arm["scored"] - arm["conceded"], -arm["conceded"],
            -int(arm["lost_before_secured"]), int(arm["secured"]))


def ranking_ceiling(events):
    choices = Counter()
    totals = Counter()
    for e in events:
        lob, ground = e["usual"], e["reacting"]
        a, b = football_value(lob), football_value(ground)
        choices["loft better" if a > b else "ground better" if b > a else "equal"] += 1
        selected = ground if b >= a else lob
        totals.update({k:selected[k] for k in METRICS})
    return dict(choices=choices, hindsight_totals=totals)


def intervals(packets, original, candidate, repetitions=4000):
    """Resample whole matches, keeping all their paired decisions together."""
    rows = []
    for packet in packets:
        events = packet["records"]
        rows.append([len(events), *[sum(e[candidate][k] - e[original][k] for e in events) for k in METRICS]])
    draws = {k: [] for k in METRICS}
    rng = Random(317841)
    for _ in range(repetitions):
        n, *deltas = map(sum, zip(*rng.choices(rows, k=len(rows))))
        if n:
            for k, delta in zip(METRICS, deltas):
                draws[k].append(100 * delta / n)
    ranges = {}
    for k, values in draws.items():
        if values:
            values.sort()
            ranges[k] = [round(values[int(q * (len(values) - 1))], 2) for q in (.025, .975)]
    return ranges


def inspect(packets):
    seeds = [p["seed"] for p in packets]
    check(len(set(seeds)) == len(seeds), "Duplicate fixture in restart comparison")
    events = [e for p in packets for e in p["records"]]
    for packet in packets:
        ticks = [e["tick"] for e in packet["records"]]
        check(len(set(ticks)) == len(ticks) and all(e["seed"] == packet["seed"] for e in packet["records"]),
              "Duplicated restart or incorrect match identifier")
    comparable = [e for e in events if all(e[k]["target"] is not None for k in ("usual", "reacting"))]
    buckets = {
        "all": events,
        "level": [e for e in events if e["score"][0] == e["score"][1]],
        "ahead": [e for e in events if e["score"][0] > e["score"][1]],
        "same physical target": [e for e in comparable if e["usual"]["target"] == e["reacting"]["target"]],
        "different physical target": [e for e in comparable if e["usual"]["target"] != e["reacting"]["target"]],
    }
    slices = {label: dict(positions=len(rows), changes=transitions(rows, "usual", "reacting"))
              for label, rows in buckets.items()}
    timing = [e["reacting"]["first_followup_change"] for e in events if e["reacting"]["first_followup_change"] is not None]
    return dict(matches=len(seeds), matches_with_opportunities=sum(bool(p["records"]) for p in packets),
                positions=len(events), physical_targets_available=len(comparable), slices=slices,
                action_ranking=ranking_ceiling(events),
                paired_interval_per_100=intervals(packets, "usual", "reacting"),
                fixed_to_reacting=transitions(events, "fixed", "reacting"),
                changed_followup=len(timing), median_ticks_to_first_changed_followup=median(timing) if timing else None,
                examples=[dict(seed=e["seed"], tick=e["tick"], score=e["score"],
                               original=e["usual"], reacting={k:e["reacting"][k] for k in (*METRICS, "kick", "target")})
                          for e in events if any(e["usual"][k] != e["reacting"][k] for k in ("scored","conceded"))])


def run(group):
    summary = read(ROOT / (group + "-result.json"))
    paths = read(SOURCE / "native-trajectories/design.json")["fixtures"][group]
    packets = [read(ROOT / group / Path(p).name.replace("match-", "seed-")) for p in paths]
    result = inspect(packets)
    check((result["matches"], result["positions"]) == (summary["matches"], summary["positions"]),
          "Different fixtures or restarts in paired outcome comparison")
    for key, transition in result["slices"]["all"]["changes"].items():
        check((transition.get("original", 0), transition.get("candidate", 0)) ==
              (summary["arms"]["usual"][key], summary["arms"]["reacting"][key]), "Different aggregate outcomes")
    dest = ROOT / (group + "-paired-outcomes.json")
    save(dest, result)
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("public", "archived"))
    run(parser.parse_args().group)
