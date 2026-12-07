"""Show two plausible receiving positions for a short pass using pre-kick observations."""
from math import dist as distance

import numpy as np
from calibrate_native_pass_targets import OUT as CALIBRATION
from compare_clean_defenses import frozen_json
from hard_evals import DEVELOPMENT, verified_game
from hard_replay_evals import FINISHING, pack, replace_observations
from native_pass_target import dist, geometry
from pass_release_routes import for_receiver
from qualify_unranked_defender_options import OUT as MATCHES
from short_pass_projection import projected
from shot_preparation import metres
from show_the_receivers_next_shot import shooting_view


def describe(case, rows, weights):
    text = case["observation"]
    if "p" not in case["buttons"]:
        return text
    i = case["tick"]
    s = rows[i]["state"]
    x, mask, _, _ = geometry(rows, i, "p")
    z = np.clip((x - weights["mean"]) / weights["scale"], -7, 7)
    probabilities = dist(z[None, :, :], mask[None, :], weights["w"])[0]
    ball = metres(s["ball"])
    options = []
    for runner in np.argsort(-probabilities, kind="stable")[:2]:
        shirt = int(runner)
        outlet = for_receiver(s, shirt, "p")
        arrival = min(10, 2 + distance(ball, projected(s, "ours", shirt, 4)) / 1.6)
        position = projected(s, "ours", shirt, arrival)
        room = f'{outlet["lane"]:.1f} m lane clearance, ' if outlet else ""
        options.append(f'#{shirt}, {room}{shooting_view(s, position, arrival)}')
    clauses = text.split(" | ")
    replaced = False
    for j, clause in enumerate(clauses):
        if "p=short pass." in clause:
            prefix = clause.partition("p=short pass.")[0]
            clauses[j] = prefix + "p=short pass. Possible receivers in estimated order: " + " or ".join(options)
            replaced = True
    assert replaced
    return " | ".join(clauses)


def main():
    block = {seed: i for i, seeds in enumerate(DEVELOPMENT, 1) for seed in seeds}
    cases, _ = pack(FINISHING)
    observations = {}
    with np.load(CALIBRATION / "target-estimator.npz") as weights:
        for c in cases:
            game = verified_game(MATCHES / f'screen-{block[c["seed"]]}/current', c["seed"])
            observations[c["id"]] = describe(c, game["decisions"][:c["tick"] + 1], weights)
    replace_observations(cases, observations)
    frozen_json(FINISHING / "two-possible-receivers.json", observations)


if __name__ == "__main__":
    main()
