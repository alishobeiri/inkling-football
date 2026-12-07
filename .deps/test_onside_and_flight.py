"""Test the interaction of offside awareness and defending long free kicks on matched fixtures."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from audit_turnover_steps import events, totals
from match_analysis import score_totals
from match_store import save
from passing_reward import passing_stats
from test_combined_defense import improvement
from test_onside_passing import config as passing_config
from test_restart_flight import SOURCE, config as restart_config, fixtures, qualification, twenty_clean_wins

OUT = SOURCE.parents[2] / "onside-and-free-kicks"
MODES = ("usual", "meet", "carry", "carry-meet")


def measure(stage, mode, seeds):
    features = passing_config("carry" if mode in ("carry", "carry-meet") else "usual")
    if mode in ("meet", "carry-meet"):
        features["restart_flight"] = restart_config("meet")["restart_flight"]
    passing = Counter()
    transitions = []
    scores = []
    for game in fixtures(OUT / stage / mode, features, seeds):
        scores.append(game["score"])
        passing.update(passing_stats(game))
        transitions.extend(events(game))
    return dict(**score_totals(scores), scores=scores, passing=passing, transitions=totals(transitions))


def main():
    groups = {"development": list(range(10557, 10589)), "confirmation": list(range(10589, 10653))}
    OUT.mkdir(exist_ok=True)
    save(OUT / "design.json", dict(groups=groups, modes=MODES,
        rule="Compare the combination to each parent and the base separately on identical full games. "
        "Require no more goals against and at least as many clean wins, with improvement on one, "
        "at most one fewer win and at least 85% of each control's scoring. Repeat on 64 new games."))
    for stage, seeds in groups.items():
        with ThreadPoolExecutor(max_workers=len(MODES)) as pool:
            jobs = {mode: pool.submit(measure, stage, mode, seeds) for mode in MODES}
            result = {mode: job.result() for mode, job in jobs.items()}
        save(OUT / f"{stage}.json", result)
        print(stage, {mode: [r[k] for k in ("wins", "clean_wins", "goals_for", "goals_against")]
                      for mode, r in result.items()}, flush=True)
        if not all(improvement(result["carry-meet"], result[other]) for other in MODES[:-1]):
            save(OUT / "decision.json", dict(stopped=stage))
            return
    folder, result = qualification(OUT / "confirmation/carry-meet", "medium")
    if result["passed"] and twenty_clean_wins(result["scores"]):
        qualification(folder, "hard")


if __name__ == "__main__":
    main()
