"""Check the receiver named at kick time against the next actual teammate in held-out matches."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import dist

from fit_pass_counter_risk import OUT, fixtures
from match_store import load_match, save
from pass_counter_risk import POWER, pass_facts, ready
from tactical_context import xy


def receiving_shirt(rows, index):
    state = rows[index]["state"]
    for row in rows[index + 1:index + 41]:
        after = row["state"]
        if after["mode"] != "normal" or after["score"] != state["score"] or after["possession"][0] == 1:
            break
        side, shirt = after["possession"]
        if side == 0 and shirt != state["active"]:
            return shirt
    return None


def inspect(path):
    game = load_match(path)
    rows = game["decisions"] + [dict(state=game["final_state"])]
    counts = defaultdict(Counter)
    for i, row in enumerate(rows[:-140]):
        key = row["reply"]
        if key not in POWER or not ready(rows, i):
            continue
        totals = counts[row["action"]]
        totals["attempts"] += 1
        actual = receiving_shirt(rows, i)
        if actual is None:
            continue
        _, facts = pass_facts(rows, i, key)
        totals["completed"] += 1
        totals["identified"] += actual == facts["receiver"]
        if facts["lane"] >= 2.5 and facts["room"] >= 3.5:
            totals["apparently_free"] += 1
            totals["identified_when_free"] += actual == facts["receiver"]
        # Use both shirts' positions at decision time to measure the size of a miss.
        positions = row["state"]["ours"]
        totals["different_by_ten_metres"] += dist(xy(positions[actual]), xy(positions[facts["receiver"]])) * 54.4 >= 10
    return counts


if __name__ == "__main__":
    paths = fixtures()
    totals = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for counts in pool.map(inspect, paths):
            for action, values in counts.items():
                totals[action].update(values)
    save(OUT/"target-accuracy.json", dict(matches=len(paths), actions=totals))
    print(totals)
