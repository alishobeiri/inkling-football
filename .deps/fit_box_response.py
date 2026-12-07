"""Learn when a defensive button improves subsequent scoring from paired native replays."""
from collections import Counter
import json

import numpy as np

from box_approach import predictors, recommended
from branch_box_approach import CACHE, MODES, OUT, PARENT, ROOT, cohort, groups
from evaluate_inkling import DecisionCache
from match_store import save


def fit(cases, ridge):
    models = {}
    for m in MODES[1:]:
        data = [c for c in cases if m in c["outcomes"]]
        x = np.array([predictors(c) for c in data])
        base = [c["outcomes"]["usual"] for c in data]
        alt = [c["outcomes"][m] for c in data]
        # The label comes from the paired score difference at ten seconds. A regain on its
        # own is insufficient evidence to promote an action.
        y = np.array([1.5*(b["ga"]-a["ga"])+(a["gf"]-b["gf"]) for a,b in zip(alt,base)])
        mean, sd = x.mean(0), x.std(0).clip(.05)
        z = np.column_stack((np.ones(len(x)),(x-mean)/sd))
        w = np.linalg.solve(z.T@z+ridge*np.eye(z.shape[1]),z.T@y)
        weights = w[1:]/sd
        models[m] = dict(bias=float(w[0]-mean@weights),weights=weights.tolist())
    return models


def score(cases, config):
    c = Counter()
    for r in cases:
        m = recommended(r,config)
        base = r["outcomes"]["usual"]
        action = r["outcomes"][m] if m else base
        c.update(cases=1, changed=m is not None, gf=action["gf"], ga=action["ga"], parent_gf=base["gf"],
                 parent_ga=base["ga"], attack_goal=action["original_attack_goal"],
                 parent_attack_goal=base["original_attack_goal"])
        if m:
            c[m] += 1
    return c


def good(r, min_changed, saved):
    return (r["changed"]>=min_changed and r["parent_ga"]-r["ga"]>=saved and r["gf"]>=r["parent_gf"]
            and r["attack_goal"]<=r["parent_attack_goal"])


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    save(OUT/"ranking-design.json",dict(
         training="Predict the paired ten-second scoring change with three ridge regressions. A goal prevented "
                  "counts 1.5 times a goal scored. Use five folds by match, four regularization strengths and "
                  "three minimum advantages. Require at least 30 altered actions and two fewer concessions "
                  "without sacrificing goals scored on out-of-fold predictions. Freeze the best rule before "
                  "examining reserved snapshots.",
         validation="On sixty reserved fixtures require at least 15 interventions, a further reduction of one "
                    "or more goals, and no goals scored lost. Then test full games with Inkling choosing buttons."))
    splits = groups()
    files = sorted((OUT/"train").glob("seed-*.json"))
    if not (OUT/"training.json").is_file() or len(files) != len(splits["train"]):
        raise RuntimeError("Training replays are incomplete")
    train = [r for p in files for r in json.loads(p.read_text())["records"]]
    seeds = sorted({r["seed"] for r in train})
    fold = {s:i%5 for i,s in enumerate(seeds)}
    ranking = []
    for ridge in (5,20,60,160):
        reports = {margin:Counter() for margin in (.02,.08,.16)}
        for k in range(5):
            models = fit([r for r in train if fold[r["seed"]] != k],ridge)
            held = [r for r in train if fold[r["seed"]] == k]
            for margin, report in reports.items():
                report.update(score(held,dict(models=models,margin=margin)))
        ranking.extend(dict(ridge=ridge,margin=margin,metrics=r) for margin,r in reports.items())
    save(OUT/"ranking-cross-validation.json",ranking)
    viable = [r for r in ranking if good(r["metrics"],30,2)]
    if not viable:
        save(OUT/"ranking-decision.json",dict(stopped="training folds"))
        print("No score-improving cross-validated ranking",flush=True)
        return
    r = max(viable,key=lambda r:(r["metrics"]["parent_ga"]-r["metrics"]["ga"],r["metrics"]["gf"],r["ridge"]))
    config = dict(models=fit(train,r["ridge"]),margin=r["margin"])
    save(OUT/"ranking.json",dict(config=config,cross_validation=r))
    cache = DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        val = score(cohort(splits["test"],"test",cache),config)
    finally:
        cache.db.close()
    verdict = dict(reserved=val,advance=good(val,15,1))
    save(OUT/"ranking-decision.json",verdict)
    print("out of fold",r,"reserved",verdict,flush=True)


if __name__ == "__main__":
    main()
