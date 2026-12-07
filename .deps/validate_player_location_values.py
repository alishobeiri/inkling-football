"""Test the incremental value of receiver identity on independent medium match seeds."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np

from compare_box_receiver_handoffs import OUT as BOX
from compare_clean_defenses import frozen_json
from compare_regain_first_headings import OUT as CHAMPION
from map_value_after_receiving import OUT as HIST, collect, games
from match_store import save
from test_repeated_sprint_in_matches import OUT as SPRINT


OUT = HIST / "out-of-sample-player-location"
MODES = ("global", "place", "place_role", "place_role_player")
BANDWIDTH = 12
PRIOR = 20


def audit(path):
    return collect(path, OUT / "receptions")


def rate(y, weights, backoff):
    return (weights @ y + PRIOR * backoff) / (weights.sum() + PRIOR)


def predict(train, test):
    # Use signed pitch coordinates so the two wings can have different values.
    xy = np.array([[r["x"], r["y"]] for r in train])
    goals = np.array([[r["scored"], r["conceded"]] for r in train])
    family = np.array([r["family"] for r in train])
    shirts = np.array([r["shirt"] for r in train])
    global_mean = goals.mean(axis=0)
    all_predictions = []
    for r in test:
        delta = xy - [r["x"], r["y"]]
        weights = np.exp(-np.square(delta).sum(axis=1) / (2 * BANDWIDTH ** 2))
        place = rate(goals, weights, global_mean)
        role = family == r["family"]
        place_role = rate(goals, weights * role, place)
        # A unique player in a role family adds no separate evidence about identity.
        player = place_role
        if len(set(shirts[role])) > 1:
            player = rate(goals, weights * (shirts == r["shirt"]), place_role)
        all_predictions.append([global_mean, place, place_role, player])
    return np.array(all_predictions)


def held_out():
    other_dirs = [Path(json.loads((CHAMPION / "qualification.json").read_text())["path"]),
                  BOX / "forecast-and-deliberate/development/usual",
                  BOX / "forecast-and-deliberate/confirmation/usual", SPRINT / "development/usual"]
    return [p for folder in other_dirs for p in sorted(folder.glob("match-*.json"))]


def main():
    train_paths = games()
    test_paths = held_out()
    assert len(set(p.stem for p in test_paths)) == len(test_paths) == 80
    assert not {p.stem for p in test_paths}.intersection(p.stem for p in train_paths)
    (OUT / "receptions").mkdir(exist_ok=True, parents=True)
    frozen_json(OUT / "design.json", dict(train=[p.stem for p in train_paths], test=[str(p) for p in test_paths],
        bandwidth_metres=BANDWIDTH, prior_weight=PRIOR, methods=MODES, method=
        "Predict goals scored and conceded in the 30 simulator seconds following an actual completed open-play pass. "
        "Freeze the historical reception dataset and all smoothers before extracting the independent medium replays. "
        "Compare the global average with a local Gaussian field estimate, then teammates in the same role family, "
        "then the same shirt within the same family. Use 20 parent-weighted receptions at each level. "
        "Average squared prediction error across receptions and obtain paired 95 percent intervals for error changes "
        "by resampling whole matches, including all their receptions. Negative changes favor the added information. "
        "Primary endpoint is 30-second net-goal prediction error. Also report separate scoring and conceding errors."))
    train = [r for p in train_paths for r in json.loads((HIST / p.name.replace("match-", "seed-")).read_text())["receipts"]]
    with ProcessPoolExecutor(max_workers=2) as pool:
        matches = list(pool.map(audit, test_paths))
    test = [r for m in matches for r in m["receipts"]]
    scores = summarize(test, predict(train, test), [m["seed"] for m in matches])
    report = dict(train_matches=len(train_paths), train_receptions=len(train), test_matches=len(matches),
        test_receptions=len(test), actual_goals_in_reception_windows=[sum(r[k] for r in test) for k in ("scored","conceded")], scores=scores)
    save(OUT / "result.json", report)
    print(json.dumps(report), flush=True)


def summarize(test, pred, seeds):
    obs = np.array([[r["scored"], r["conceded"]] for r in test])
    err = pred - obs[:, None, :]
    losses = np.dstack([np.square(err[:,:,0] - err[:,:,1]), np.square(err)])
    labels = ("net", "scored", "conceded")
    ids = np.array([r["seed"] for r in test])
    counts = np.array([np.count_nonzero(ids == s) for s in seeds])
    sums = np.array([losses[ids == s].sum(axis=0) for s in seeds])
    rng = np.random.default_rng(93751)
    boot = rng.integers(len(seeds), size=(5000, len(seeds)))
    draws = sums[boot].sum(axis=1) / counts[boot].sum(axis=1)[:,None,None]
    means = losses.mean(axis=0)
    results = {}
    for j, mode in enumerate(MODES):
        result = {"mse": dict(zip(labels, means[j].tolist(), strict=True))}
        if j:
            change = draws[:,j,:] - draws[:,j-1,:]
            result["change_from_previous"] = {s: dict(mean=float(means[j,k]-means[j-1,k]),
                interval95=np.quantile(change[:,k], [.025,.975]).tolist()) for k,s in enumerate(labels)}
        results[mode] = result
    return results


if __name__ == "__main__":
    main()
