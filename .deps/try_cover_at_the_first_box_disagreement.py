"""Test a deployable choice of defensive scheme on two already played, fully verified trajectories."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_clean_defenses import frozen_json
from hard_box_cover_evals import lane_cover
from hard_eval_metrics import comparison
from hard_evals import check, first_difference, read, signature, verified_game
from match_store import save
from play_the_box_entry_comparison import TRIAL
from replay_box_entry_choices import fixtures


OUT = TRIAL / "cover-at-first-disagreement"


def use_extra_help(state):
    side, carrier = state["possession"]
    check(side == 1 and state["mode"] == "normal", "The carrier must be visible at the box")
    return lane_cover(state, carrier) == "no outfielder"


def inspect(paths):
    baseline, coached = paths
    seed = int(baseline.stem[6:])
    a, b = (verified_game(path.parent, seed) for path in paths)
    tick = first_difference(a, b)
    coached_selected = False
    if tick is not None:
        row = b["decisions"][tick]
        check(row["box_entry_read"]["original"] == a["decisions"][tick]["reply"],
              "First difference was not the proposed defensive change")
        coached_selected = use_extra_help(row["state"])
    return dict(seed=seed, current=a["score"], challenger=(b if coached_selected else a)["score"],
                first_changed_frame=tick if coached_selected else None, first_disagreement=tick,
                used_coaching=coached_selected)


def main():
    groups = fixtures()
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)), coaching=signature(TRIAL/"experiment.json"),
        method="Use both ordinary hosted reads up to the first different button. At that moment, if no "
        "outfield player covers the shooting lane, commit to the box-entry coaching for the rest of the match. "
        "Otherwise keep the incumbent for the rest of the match. Use only public pitch state to choose. "
        "Both complete trajectories are already natively verified, including every shared pre-choice state. "
        "Apply the same frozen rule to 40 public and 60 separate games. Require both to pass before fresh play."))
    stages = {}
    for split, stage in (("public","screen"),("archived","separate")):
        paths = [(p, TRIAL/f"{stage}-{i//20+1}"/"challenger"/p.name) for i,p in enumerate(groups[split])]
        with ProcessPoolExecutor(2) as pool:
            pairs = list(pool.map(inspect, paths))
        result = comparison(pairs)
        save(OUT/(split+".json"),dict(**result,pairs=pairs))
        stages[split] = result["passed"]
        print(split,result["totals"],result["passed"],flush=True)
    save(OUT/"decision.json",dict(advance=all(stages.values()),stages=stages))


if __name__ == "__main__":
    main()
