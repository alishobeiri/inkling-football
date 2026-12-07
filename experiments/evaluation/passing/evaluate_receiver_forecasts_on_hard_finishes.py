"""Compare the displayed receiver with a previously fitted model on the same Hard pass forks."""
from pathlib import Path

import numpy as np

from calibrate_native_pass_targets import OUT as CALIBRATION
from hard_event_evals import OUT
from hard_evals import check, read, signature, verified_game
from match_store import save
from native_pass_target import dist, geometry


def main():
    labels = read(OUT / "receiver-forecasts.json")
    training = read(CALIBRATION / "design.json")["fixtures"]
    estimator = CALIBRATION / "target-estimator.npz"
    prior = {Path(f).stem for group in training.values() for f in group}
    rows = []
    with np.load(estimator) as weights:
        for name, label in labels.items():
            case = read(OUT / "finishing" / f"{name}.json")
            path = Path(case["match"])
            check(path.stem not in prior, "Overlap with earlier receiver estimator fixtures")
            observed = verified_game(path.parent, case["seed"])["decisions"][:case["tick"] + 1]
            x, mask, _, _ = geometry(observed, len(observed) - 1, "p")
            z = np.clip((x - weights["mean"]) / weights["scale"], -7, 7)
            probabilities = dist(z[None, :, :], mask[None, :], weights["w"])[0]
            order = np.argsort(-probabilities, kind="stable")
            rows.append(dict(id=name, observed=label, rank=[int(k) for k in order[:2]],
                             probability=float(probabilities[order[0]])))
    result = {}
    for outcome in ("engine_target", "actual_receiver"):
        eligible = [r for r in rows if r["observed"][outcome] is not None]
        result[outcome] = dict(eligible=len(eligible),
            displayed=sum(r["observed"]["forecast_shirt"] == r["observed"][outcome] for r in eligible),
            frozen_model=sum(r["rank"][0] == r["observed"][outcome] for r in eligible),
            in_top_two=sum(r["observed"][outcome] in r["rank"] for r in eligible))
    save(OUT / "alternate-receiver-forecast.json", dict(estimator_sha256=signature(estimator),
         training_design_sha256=signature(CALIBRATION / "design.json"), results=result, cases=rows))
    print(result)


if __name__ == "__main__":
    main()
