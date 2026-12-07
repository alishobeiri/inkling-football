"""Estimate a pass's 30-second advantage with a small table of comparable attempts."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np

from compare_clean_defenses import frozen_json
from compare_pass_roles_in_matches import OUT as PLAYER_RESULTS
from compare_regain_first_headings import OUT as TOUCH_RESULTS
from estimate_paired_pass_returns import effect
from match_store import load_match, save
from paired_pass_returns import OUT as MATCHED, engine
from player_pass_value import family
from replay_outlet_afterstates import HISTORY, files
from short_pass_projection import projected
from shot_preparation import metres

OUT = PLAYER_RESULTS / "receiver-zone-table"
MODES = ("origin", "location", "role", "shirt")
PRIOR_COUNT = 12
NEW = "new-medium"


def fixtures(group):
    if group == NEW:
        return sorted((TOUCH_RESULTS / "development/usual").glob("match-*.json"))
    if group == "roles_new":
        return sorted((PLAYER_RESULTS / "development/usual").glob("match-*.json"))
    return files(group)


def depth(x):
    return "defensive" if x < -18.1 else "attacking" if x > 18.1 else "middle"


def destination(x, y):
    if abs(x) > 37.9 and abs(y) < 20.2:
        return "own box" if x < 0 else "opponent box"
    lane = "central" if abs(y) < 11 else "channel" if abs(y) < 22 else "wide"
    return f"{depth(x)} {lane}"


def describe(state, arm, nearest):
    shirt = arm["shirt"]
    roles = state["ours_roles"]
    role = roles[shirt]
    shared_role = sum(r == role and on for r, on in zip(roles, state["ours_active"])) > 1
    route = [arm["kick"], "nearest" if arm["aim"] == nearest else "other"]
    origin = depth(metres(state["ball"])[0])
    zone = destination(*projected(state, "ours", shirt, 6))
    role_name = family(role)
    levels = [route, route + [origin], route + [origin, zone], route + [origin, zone, role_name]]
    if shared_role:
        levels.append(levels[-1] + [str(role), str(shirt)])
    return ["/".join(parts) for parts in levels]


def load_case(job):
    stage, path = job
    root = OUT if stage == NEW else MATCHED
    [case] = json.loads((root / stage / path.name.replace("match-", "seed-")).read_text())["records"]
    game = load_match(path)
    assert case["seed"] == game["seed"]
    s = game["decisions"][case["tick"]]["state"]
    arms = case["arms"]
    assert len(arms) == 6 and arms[0]["kick"] == "p"
    return dict(seed=game["seed"], keys=[describe(s, arm, arms[0]["aim"]) for arm in arms],
                thirty=[a["thirty"] for a in arms], final=[a["final"] for a in arms],
                pair=case["full_comparison"])


def load_cases(groups):
    jobs = [(group, path) for group in groups for path in fixtures(group)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        return list(pool.map(load_case, jobs))


def fit():
    rows = load_cases(HISTORY)
    assert len(rows) == len({r["seed"] for r in rows}) == 100
    groups = defaultdict(list)
    for r in rows:
        outcomes = np.asarray(r["thirty"])
        delta = (outcomes[:, 0] - outcomes[:, 1]) - (outcomes[0, 0] - outcomes[0, 1])
        per_state = defaultdict(list)
        for keys, value in zip(r["keys"], delta, strict=True):
            for key in keys:
                per_state[key].append(int(value))
        for key, values in per_state.items():
            groups[key].append(float(np.mean(values)))
    table = {key: [len(values), sum(values)] for key, values in groups.items()}
    frozen_json(OUT / "table.json", dict(training_seeds=sorted(r["seed"] for r in rows), cells=table))


def predict(keys, mode, table):
    depth_limit = MODES.index(mode) + 2
    value = 0.
    for key in keys[:depth_limit]:
        count, total = table.get(key, (0, 0.))
        value = (total + PRIOR_COUNT * value) / (count + PRIOR_COUNT)
    return value


def evaluate(groups, name):
    model = json.loads((OUT / "table.json").read_text())
    rows = load_cases(groups)
    seeds = {row["seed"] for row in rows}
    assert len(rows) == len(seeds) and not seeds.intersection(model["training_seeds"])
    scores, choices, full_choices = {}, {}, {}
    for mode in ("nearest", *MODES):
        selected, final_selected = [], []
        for r in rows:
            values = [predict(keys, mode, model["cells"]) if mode != "nearest" else 0. for keys in r["keys"]]
            # The reference is the same attempted action as itself, with exactly zero advantage.
            values[0] = 0.
            selected.append(max(range(6), key=values.__getitem__))
            final_selected.append(max((0, r["pair"]), key=values.__getitem__))
        counts = np.array([r["thirty"][i] for r, i in zip(rows, selected, strict=True)])
        final = np.array([r["final"][i] for r, i in zip(rows, final_selected, strict=True)])
        scores[mode] = dict(thirty=counts.sum(axis=0).tolist(), final=final.sum(axis=0).tolist())
        choices[mode], full_choices[mode] = selected, final_selected
    contrasts = {}
    for base, candidate in zip(("nearest", *MODES), MODES):
        record = {}
        for horizon, selected in (("thirty", choices), ("final", full_choices)):
            changes = []
            for row, a, b in zip(rows, selected[candidate], selected[base], strict=True):
                ua, ub = row[horizon][a], row[horizon][b]
                changes.append((ua[0] - ua[1]) - (ub[0] - ub[1]))
            record[horizon] = effect(changes)
            record[horizon]["different_choices"] = sum(a != b for a,b in zip(selected[candidate],selected[base]))
        contrasts[f"{candidate} over {base}"] = record
    save(OUT / (name + ".json"), dict(matches=len(rows), attempts=6 * len(rows), scores=scores,
                                       contrasts=contrasts, seeds=sorted(seeds)))
    print(name, scores, flush=True)


def design():
    OUT.mkdir(exist_ok=True)
    seeds = [int(p.stem.split("-")[-1]) for p in fixtures(NEW)]
    assert len(seeds) == 20
    frozen_json(OUT / "design.json", dict(new_seeds=seeds, shrinkage=PRIOR_COUNT,
        target="Difference in all goals scored minus conceded in 300 ticks, relative to aiming a ground short pass toward the nearest eligible teammate from the same snapshot. Count failed and intercepted passes.",
        method="Pool by pass button and near/other heading. Add the passer's third, projected receiving third and lane or penalty box, receiver role family, and finally shirt for players sharing their exact listed role. Left and right lanes are pooled. Give each cell twelve prior matches at its parent's mean. Use only pre-action observations to score candidates. Fit on 100 earlier seeds and freeze. Describe 60 earlier held-out seeds and confirm on 20 additional separate medium fixtures, one position and six simulated alternatives per seed. All six play for 30 seconds and one preselected random comparison also runs to full time against the nearest short pass. Before advancing a more detailed score, require a positive lower match-bootstrap limit for its incremental 30-second goal difference on the new set and no additional concessions."))


def collect_new():
    from branch_return_run import collect
    from compare_dribble_pursuit import CACHE, ROOT
    from dotenv import load_dotenv
    from evaluate_inkling import DecisionCache
    load_dotenv(ROOT / ".env")
    paths = fixtures(NEW)
    checkpoint = (paths[0].parent / "sampler-checkpoint.txt").read_text().strip()
    cache = DecisionCache(CACHE, "", checkpoint)
    try:
        records = collect(paths, NEW, cache, OUT, __file__)
        assert len(records) == 20
    finally:
        cache.db.close()


def verify_new():
    from estimate_paired_pass_returns import verify
    paths = fixtures(NEW)
    replay = partial(verify, stage=NEW, source=OUT, all_arms=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        checks = list(pool.map(replay, paths))
    assert len(checks) == 20 and all(len(r["verified"]) == 6 for r in checks)
    save(OUT / "new-verified.json", checks)


def receivers():
    from audit_pass_value_receivers import audit
    from collections import Counter
    paths = fixtures(NEW)
    with ProcessPoolExecutor(max_workers=2) as pool:
        cases = list(pool.map(audit, [(NEW, p, OUT) for p in paths]))
    distribution = {k: Counter() for k in ("p","l","h")}
    for r in cases:
        for a in r["options"]:
            distribution[a["kick"]][a["outcome"]] += 1
    assert all(sum(values.values()) == 2*len(paths) for values in distribution.values())
    save(OUT / "new-recipients.json", dict(counts=distribution, cases=cases))


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "--engine":
        engine(Path(sys.argv[2]), sys.argv[3], destination=OUT, full_pair=True)
    elif command == "fit":
        design()
        fit()
        evaluate(("fresh", "roles_new"), "previous-holdouts")
    elif command == "new":
        assert (OUT / "table.json").is_file()
        collect_new()
        evaluate((NEW,), "new-holdout")
    elif command == "verify":
        verify_new()
    elif command == "receivers":
        receivers()
