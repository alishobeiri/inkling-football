"""Estimate open-play goal probabilities by starting ball cell from archived 11v11 decisions."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from extract_action_values import ACTIONS, DIFFICULTY, DIRECTIONS, MODES, NUM, OUT, TMP

NX, NY = 16, 9
NC = NX * NY
PHASES = ("controlled_carrier", "teammate_carrier", "opponent_carrier", "loose_ball")
HEADINGS = (*DIRECTIONS, "unspecified")
RELATIVE = ("toward_goal", "across_goal", "away_from_goal", "unspecified")
GROUPS = ("short_pass", "sprint_start", "sprint_movement")
LEVELS = ("easy", "medium", "hard")
MIN_DECISIONS, MIN_SEEDS = 30, 5
VALUES = ["decisions", "score_count", "concede_count", "seeds", "score_pct", "concede_pct", "net_pp"]


def make_table(*dimensions):
    # Last axis holds decisions, occasions followed by a goal for, against, and distinct seeds.
    return np.zeros((*dimensions, 4), dtype=np.int64)


def tally(table, keys, gf, ga):
    if not len(gf):
        return
    bucket = np.ravel_multi_index(tuple(keys), table.shape[:-1])
    ids, ix, n = np.unique(bucket, return_inverse=True, return_counts=True)
    flat = table.reshape(-1, 4)
    flat[ids, 0] += n
    flat[ids, 1] += np.bincount(ix, weights=gf).astype(np.int64)
    flat[ids, 2] += np.bincount(ix, weights=ga).astype(np.int64)
    flat[ids, 3] += 1


def cell(x, y):
    column = np.clip((x.astype(int) + 1000) * NX // 2000, 0, NX - 1)
    row = np.clip((y.astype(int) + 420) * NY // 840, 0, NY - 1)
    return row * NX + column


def relative_heading(rows):
    # Heading of the stick in pitch metres, relative to the vector to the centre of their goal.
    angle = rows["direction"] * (np.pi / 4)
    dx = (1000 - rows["ax"].astype(int)) * .0544
    dy = -rows["ay"].astype(int) * .0836
    length = np.hypot(dx, dy)
    dot = dx * np.cos(angle) + dy * np.sin(angle)
    cut = np.sqrt(.5) * length
    rel = np.ones(len(rows), dtype=np.int32)
    rel[dot >= cut - 1e-8] = 0
    rel[dot <= -cut + 1e-8] = 2
    rel[(rows["direction"] == 8) | (length == 0)] = 3
    return rel


def is_holdout(seed):
    key = hashlib.blake2b(str(seed).encode(), digest_size=4).digest()
    return int.from_bytes(key, "big") % 5 == 0


def coords(c):
    row, col = divmod(c, NX)
    x, y = -1 + col * 2 / NX, -.42 + row * .84 / NY
    return [col + 1, row + 1, round(x, 5), round(x + 2 / NX, 5),
            round(y, 5), round(y + .84 / NY, 5)]


def write_rates(file, table, dims, spatial=False):
    columns = list(dims)
    with (gzip.open(file, "wt", newline="") if file.suffix == ".gz" else file.open("w", newline="")) as stream:
        writer = csv.writer(stream)
        writer.writerow([*columns, *(["column_from_our_goal", "row_from_top", "x_min", "x_max", "y_min", "y_max"] if spatial else []), *VALUES])
        for key in zip(*np.nonzero(table[..., 0])):
            n, gf, ga, seeds = map(int, table[key])
            labels = [options[ix] for options, ix in zip(dims.values(), key)]
            if spatial:
                labels += coords(key[-1])
            writer.writerow([*labels, n, gf, ga, seeds, round(100*gf/n, 4), round(100*ga/n, 4), round(100*(gf-ga)/n, 4)])


def holdout_report(folds):
    train, test = folds
    # Smooth each cell toward its phase rate by 40 decisions, fitted using training seeds only.
    phase_rates = (train[:, :, 1:3].sum(axis=1) + .5) / (train[:, :, 0].sum(axis=1)[:, None] + 1)
    spatial_rates = (train[:, :, 1:3] + 40 * phase_rates[:, None, :]) / (train[:, :, :1] + 40)
    stats = {"test_decisions": int(test[:, :, 0].sum())}
    for model, p in [("possession", phase_rates[:, None, :]), ("possession_and_field_cell", spatial_rates)]:
        counts, positives = test[:, :, :1], test[:, :, 1:3]
        loss = (positives*(1-p)**2 + (counts-positives)*p**2).sum(axis=(0, 1)) / counts.sum()
        stats[model] = dict(zip(("score_brier", "concede_brier"), loss))
    return stats


def compare_directions(by_seed):
    # Standardize on the same pitch cells with identical weights in all three directions.
    # Keep original per-seed counts to bootstrap trajectories sharing a simulation seed together.
    files = np.asarray(by_seed)
    totals = files.sum(axis=0)
    rng = np.random.default_rng(20261202)
    report = {}
    for g, name in enumerate(GROUPS):
        raw = totals[g, :3]
        n, gf = raw[:, :, 0], raw[:, :, 1]
        ok = np.all((n >= MIN_DECISIONS) & (raw[:, :, 3] >= MIN_SEEDS), axis=0)
        if not np.any(ok):
            continue
        weight = n[:, ok].min(axis=0).astype(float)
        weight /= weight.sum()
        rates = ((gf[:, ok] / n[:, ok]) @ weight) * 100
        # Fixed target distribution. Resample all records on one seed together.
        seed_counts = files[:, g, :3, :, :2][:, :, ok, :].reshape(len(files), -1).astype(float)
        draws = rng.multinomial(len(files), np.full(len(files), 1/len(files)), size=250)
        replica = (draws @ seed_counts).reshape(len(draws), 3, ok.sum(), 2)
        valid = np.all(replica[..., 0] > 0, axis=(1, 2))
        boot = (replica[valid, ..., 1] / replica[valid, ..., 0]) @ weight * 100
        result = {"common_cells": int(ok.sum()), "bootstrap_valid": int(valid.sum()),
                  "toward_minus_away_pp": float(rates[0]-rates[2]),
                  "toward_minus_away_95pct": np.quantile(boot[:, 0]-boot[:, 2], [.025, .975]).tolist()}
        for d, heading in enumerate(RELATIVE[:3]):
            result[heading] = {"raw_decisions": int(n[d].sum()), "raw_score_pct": float(100*gf[d].sum()/n[d].sum()),
                               "common_cell_decisions": int(n[d, ok].sum()), "standardized_score_pct": float(rates[d])}
        report[name] = result
    return report


def main():
    index = json.loads((TMP / "index.json").read_text())
    location = make_table(3, 4, NC)
    overall = make_table(3, len(MODES), 4, len(ACTIONS))
    action_field = make_table(3, 4, len(ACTIONS), len(HEADINGS), NC)
    relative = make_table(3, len(GROUPS), len(RELATIVE), NC)
    by_seed = []
    folds = make_table(2, 4, NC)
    fold_ids = [set(), set()]
    in_play = np.zeros((3, 2), dtype=np.int64)
    for meta in index:
        level = LEVELS.index(DIFFICULTY[meta["scenario"]])
        with np.load(meta["path"], allow_pickle=False) as archive:
            rows = archive["rows"]
        tally(overall[level], [rows["mode"], rows["phase"], rows["a"]], rows["gf"], rows["ga"])
        normal = rows["mode"] == 0
        inside = (abs(rows["bx"]) <= 1000) & (abs(rows["by"]) <= 420)
        in_play[level] += [normal.sum(), (normal & inside).sum()]
        rows = rows[normal & inside]
        c = cell(rows["bx"], rows["by"])
        phase, a, heading = rows["phase"], rows["a"], rows["direction"]
        gf, ga = rows["gf"], rows["ga"]
        tally(location[level], [phase, c], gf, ga)
        if level == 1:
            fold = int(is_holdout(meta["seed"]))
            fold_ids[fold].add(meta["seed"])
            tally(folds[fold], [phase, c], gf, ga)
        tally(action_field[level], [phase, a, heading, c], gf, ga)
        own = (phase == 0)
        r = rows[own]
        rel = relative_heading(r)
        # Movement or neutral inputs with the sprint modifier active, including its activation.
        run = r["run"].astype(bool) & ((r["a"] <= NUM["bottom_left"]) | (r["a"] == NUM["sprint"]))
        selectors = (r["a"] == NUM["short_pass"], (r["a"] == NUM["sprint"]) & (r["was_running"] == 0), run)
        seed_table = make_table(len(GROUPS), len(RELATIVE), NC)
        for group, mask in enumerate(selectors):
            tally(seed_table[group], [rel[mask], c[own][mask]], r["gf"][mask], r["ga"][mask])
        relative[level] += seed_table
        if level == 1:
            by_seed.append(seed_table.astype(np.int32))
    assert not fold_ids[0].intersection(fold_ids[1])
    coverage = json.loads((OUT / "coverage.json").read_text())
    for i, name in enumerate(LEVELS):
        assert overall[i, ..., 0].sum() == coverage["by_difficulty"][name]["distinct_windows"]
        assert location[i, ..., 0].sum() == action_field[i, ..., 0].sum() == in_play[i, 1]
    assert (location[1] == folds.sum(axis=0)).all()
    np.savez_compressed(OUT/"field-values.npz", location=location, relative=relative)
    cells = {"cell": range(NC)}
    write_rates(OUT/"field-values.csv", location, {"difficulty": LEVELS, "possession": PHASES, **cells}, True)
    write_rates(OUT/"actions-by-field-and-heading.csv.gz", action_field, {"difficulty": LEVELS, "possession": PHASES, "action": ACTIONS, "heading": HEADINGS, **cells}, True)
    write_rates(OUT/"actions-by-phase.csv", overall, {"difficulty": LEVELS, "game_mode": MODES, "possession": PHASES, "action": ACTIONS})
    write_rates(OUT/"direction-values.csv", relative, {"difficulty": LEVELS, "action_group": GROUPS, "heading": RELATIVE, **cells}, True)
    report = {"grid": [NX, NY], "open_play_and_in_bounds": dict(zip(LEVELS, in_play[:, 1].tolist())),
              "open_play_before_bounds_filter": dict(zip(LEVELS, in_play[:, 0].tolist())),
              "medium_train_seeds": len(fold_ids[0]), "medium_test_seeds": len(fold_ids[1]),
              "medium_seed_holdout": holdout_report(folds), "medium_matched_directions": compare_directions(by_seed)}
    (OUT/"estimates.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
