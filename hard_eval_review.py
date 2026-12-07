"""Find the full-match decisions to review after a public Hard development run."""
import argparse
from collections import Counter
from pathlib import Path

from hard_evals import ARMS, DEVELOPMENT, check, first_difference, folder_info, read, verified_game
from match_store import after, save


def clean_win(score):
    return score[0] > 0 and score[1] == 0


def first_concession(game):
    rows = game["decisions"]
    for tick, row in enumerate(rows):
        state = row["state"]
        if after(game, tick)["score"][1] <= state["score"][1]:
            continue
        last_touch = None
        for t in range(tick, max(-1, tick - 80), -1):
            s = rows[t]["state"]
            if s["mode"] != "normal" or s["score"] != state["score"]:
                break
            if s["possession"][0] == 0:
                last_touch = dict(frame=t, shirt=s["possession"][1], own_half=s["ball"][0] < 0,
                                  action=rows[t]["action"], controlled=s["active"] == s["possession"][1])
                break
        return dict(scoring_transition=tick, last_own_control_within_8s=last_touch)


def review(scorecard, repeat=None):
    stage = read(scorecard)["stages"]["screen"]
    public = {s for block in DEVELOPMENT for s in block}
    check(all(pair["seed"] in public for pair in stage["pairs"]), "Use the public development fixtures")
    previous = {}
    if repeat:
        old_stage = read(repeat)["stages"]["screen"]
        check(old_stage["identities"]["current"] == stage["identities"]["current"], "The two incumbents differ")
        previous = {pair["seed"]: Path(pair["traces"]["current"]) for pair in old_stage["pairs"]}
        check(all(pair["seed"] in previous for pair in stage["pairs"]), "Missing incumbent repeat fixtures")
    counts = Counter()
    fixtures = []
    repeat_ticks = 0
    for pair in stage["pairs"]:
        seed = pair["seed"]
        paths = {a: Path(pair["traces"][a]) for a in ARMS}
        check(all(p.name == f"match-{seed}.json" for p in paths.values()), "The trace name disagrees with its fixture")
        games = {a: verified_game(path.parent, seed) for a, path in paths.items()}
        for arm, game in games.items():
            check(game["score"] == pair[arm], "The scorecard disagrees with the trace")
            _, _, files, settings = folder_info(paths[arm].parent)
            check(dict(files=files, settings=settings) == stage["identities"][arm], "Different runtime or policy")
        tick = first_difference(games["current"], games["challenger"])
        check(tick == pair["first_changed_frame"], "The first different action moved")
        if repeat:
            other = previous[seed]
            check(other.name == f"match-{seed}.json", "The repeat trace name disagrees with its fixture")
            check(not paths["current"].samefile(other), "An incumbent repeat needs two separate recordings")
            _, _, files, settings = folder_info(other.parent)
            check(dict(files=files, settings=settings) == stage["identities"]["current"], "Incumbent repeat runtime differs")
            original = verified_game(other.parent, seed)
            current = games["current"]
            check(first_difference(original, current) is None and original["decisions"] == current["decisions"],
                  f"Same-policy repeat diverged on seed {seed}")
            repeat_ticks += current["frames"]
        start, end = (clean_win(pair[a]) for a in ARMS)
        label = { (True, True): "retained", (True, False): "lost",
                  (False, True): "gained", (False, False): "neither" }[start, end]
        counts[label] += 1
        divergence = None
        if tick is not None:
            row = games["current"]["decisions"][tick]
            state = row["state"]
            divergence = dict(frame=tick, shirt=state["active"], ball=state["ball"][:2],
                              score=state["score"], possession=state["possession"],
                              actions={a: games[a]["decisions"][tick]["action"] for a in ARMS})
        fixtures.append(dict(seed=seed, scores={a: pair[a] for a in ARMS}, clean_win=label,
                             first_changed_action=divergence,
                             first_concession={a: first_concession(games[a]) for a in ARMS}, traces=pair["traces"]))
    return dict(matches=len(fixtures), clean_wins={k: counts[k] for k in ("gained","lost","retained","neither")},
                same_policy_repeat=(dict(matches=len(fixtures), identical_decisions=repeat_ticks,
                                         reference=str(repeat)) if repeat else None), fixtures=fixtures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scorecard", type=Path)
    parser.add_argument("--repeat", type=Path, help="An earlier scorecard containing the same incumbent and seeds")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = review(args.scorecard, args.repeat)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, report)
    print(report["clean_wins"], report["same_policy_repeat"])
