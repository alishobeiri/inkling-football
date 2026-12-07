"""Cross-check the own-goal policy in the regular player and qualify it on fresh full fixtures."""
from shutil import copyfile
import sys
from time import sleep

from compare_clean_defenses import frozen_json
from hard_evals import CACHE, TRIALS, check, identity, play_block, put_profile, read, reserve, run, verified_game
from match_store import save
from study_second_defender import LEDGER
from test_goalward_kicks_to_the_final_whistle import LOFT, OUT as DEVELOPMENT


OUT = TRIALS / "own-goal-momentum-v1"
FOCAL = (818018037, 1724212606)


def main(on_goal_line=False):
    spec = read(DEVELOPMENT / "policy.json")
    development = DEVELOPMENT.parent / "goal-line-intersection-full-development" if on_goal_line else DEVELOPMENT
    out = TRIALS / "own-goal-running-line-v1" if on_goal_line else OUT
    focal = (*FOCAL, 266530282) if on_goal_line else FOCAL
    selected = LEDGER / read(LEDGER / "selection.json")["player"]
    check(identity(selected) == read(DEVELOPMENT / "design.json")["source"], "Changed full-game comparator")
    current, player = (out / "players" / a for a in ("current", "challenger"))
    put_profile(selected, current)
    player.mkdir(exist_ok=True, parents=True)
    features = read(selected / "features.json")
    cfg = dict(describe_loft=spec["chosen"] == LOFT)
    if on_goal_line:
        check(cfg["describe_loft"] and read(development / "design.json")["rule"] == "run aimed between posts",
              "Different running-line policy")
        cfg["goal_line_only"] = True
    frozen_json(player / "features.json", dict(features, goalward_kick=cfg))
    for name in ("tactics.txt", "sampler-checkpoint.txt"):
        if not (player / name).exists():
            copyfile(selected / name, player / name)
        check((player / name).read_bytes() == (selected / name).read_bytes(), "Different tactics or checkpoint")
    design = reserve(out)
    folder = out / "screen-1" / "challenger"
    check(set(focal) <= set(design["screen"][0]), "Expected focal development fixtures")
    play_block(player, folder, focal, CACHE)
    checks = []
    for seed in focal:
        case = development / "public" / f"seed-{seed}.json"
        while not case.exists():
            sleep(5)
        r = read(case)["records"][0]
        g = verified_game(folder, seed)
        old = verified_game(DEVELOPMENT.parent / "screen-1" / "current", seed)
        start = r.get("tick", len(g["decisions"]))
        check(all((a["state"], a["reply"]) == (b["state"], b["reply"]) for a,b in
                  zip(g["decisions"][:start],old["decisions"][:start],strict=True)), "Different kickoff prefix")
        check("".join(z["reply"] for z in g["decisions"][start:]) == r.get("buttons","") and g["score"] == r["challenger"],
              "Standalone fork and normal match produced different inputs or full-time result")
        checks.append(dict(seed=seed, decisions=g["frames"], incumbent=old["score"], candidate=g["score"],
                           reviewed=sum("goalward_kick" in row for row in g["decisions"])))
    save(out / "native-entrypoint-check.json", checks)
    print("Native full match and fork agree", checks, flush=True)
    while not (development / "scorecard.json").exists():
        sleep(5)
    if not read(development / "scorecard.json")["passed"]:
        save(out / "development-decision.json", dict(advance=False, scorecard=str(development / "scorecard.json")))
        print("Kept incumbent after full-match development", flush=True)
        return
    report = run(out, [current, player], "reliability", CACHE)
    print(report["verdict"], report.get("reliability"), flush=True)


if __name__ == "__main__":
    main("--on-goal-line" in sys.argv[1:])
