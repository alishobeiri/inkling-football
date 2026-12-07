"""Learn when the loose-ball race really will turn into an opposing touch within 0.6 seconds."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from anticipate_loss import briefing, race_features
from audit_running_balls import fixtures as archives
from match_store import load_match, save
from test_anticipate_loss import RAW, ROOT, config

OUT = RAW / "calibrated"
PROJECT = RAW.parents[1]


def examples(path):
    game = load_match(path)
    game["features"] = config("recover")
    rows = game["decisions"]
    result = []
    for i, r in enumerate(rows[:-6]):
        if briefing(game, i) is None:
            continue
        hit = False
        for next_row in rows[i+1:i+7]:
            s = next_row["state"]
            if s["mode"] != "normal" or s["score"] != r["state"]["score"]:
                break
            if s["possession"][0] != -1:
                hit = s["possession"][0] == 1
                break
        result.append((race_features(r["state"]), hit))
    return result


def paths(folders):
    return [p for name in folders for p in sorted((PROJECT/name).glob("match-*.json"))]


def main():
    OUT.mkdir(exist_ok=True)
    fit = archives() + paths(["central-break/development/usual", "central-break/confirmation/usual",
                              "shared-marking/development/original", "shared-marking/confirmation/original"])
    selection = paths(["long-free-kick/confirmation/meet"])
    test = paths(["contested-regain/development/original", "defensive-offside-line/development/original",
                  "long-free-kick/development/meet"])
    assert len(selection) == 40 and len(test) == 60
    all_paths = fit + selection + test
    assert len(set(p.name for p in all_paths)) == len(all_paths)
    groups = dict(fit=fit, selection=selection, test=test)
    save(OUT/"split.json", {k:[str(p.relative_to(ROOT)) for p in ps] for k, ps in groups.items()})
    save(OUT/"forecast-design.json", dict(label="Opponent makes the first recorded touch within six ticks in normal play.",
         selection="Fit ridge logistic regression on the prior discovery fixtures plus separate development matches. "
                   "Choose greatest coverage at 80% precision on at least 15 cases over forty separate fixtures. "
                   "Require at least 75% accuracy among 20 selected opportunities in sixty unused fixtures."))
    arrays = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for k in ("fit","selection"):
            rows = [record for game in pool.map(examples, groups[k]) for record in game]
            x, y = zip(*rows)
            arrays[k] = np.asarray(x), np.asarray(y, float)
    x, y = arrays["fit"]
    mean, sd = x.mean(0), x.std(0).clip(.001)
    a = np.column_stack((np.ones(len(y)), (x-mean)/sd))
    w = np.zeros(a.shape[1])
    ridge = np.diag([.001] + [3.]*(len(w)-1))
    for _ in range(40):
        prob = 1/(1+np.exp(-np.clip(a@w, -35,35)))
        step = np.linalg.solve(a.T@((prob*(1-prob))[:,None]*a)+ridge, a.T@(prob-y)+ridge@w)
        w -= step
        if abs(step).max() < 1e-6:
            break
    weights = w[1:]/sd
    bias = float(w[0]-mean@weights)
    vx, vy = arrays["selection"]
    z = vx@weights+bias
    thresholds = []
    for t in np.arange(0., 3.1, .1):
        selected = z >= t
        count = int(selected.sum())
        if count >= 15 and vy[selected].mean() >= .80:
            thresholds.append((count, float(t), int(vy[selected].sum())))
    if not thresholds:
        save(OUT / "decision.json", dict(stopped="calibration", eligible=len(vy), actual=int(vy.sum())))
        print("stopped on calibration", len(y), len(vy), flush=True)
        return
    count, cut, hits = max(thresholds, key=lambda row: row[0])
    save(OUT/"model.json", dict(model=dict(weights=weights.tolist(), bias=bias, minimum_logit=cut),
         fit=len(y), validation=dict(n=len(vy), selected=count, actual=hits)))
    print("fit", len(y), "selection", hits, count, "of", len(vy), flush=True)


if __name__ == "__main__":
    main()
