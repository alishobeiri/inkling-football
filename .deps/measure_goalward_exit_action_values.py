"""Measure the returns available from turning instead of a goalward kick on both fixture sets."""
import sys
from collections import Counter
from pathlib import Path

from branch_return_run import collect
from check_native_exits_from_two_own_goals import exit_for
from compare_clean_defenses import frozen_json
from hard_evals import check, read
from match_store import save
from test_counterattack_outlet_context import cached_player
from test_kicks_while_running_at_our_goal import PARENT, archived, engine


OUT = PARENT / "goalward-exit-action-values"


def main():
    OUT.mkdir(exist_ok=True)
    reference = PARENT / "ranked-goalward-kick-replays"
    frozen_json(OUT / "design.json", dict(source=read(reference / "design.json")["fixtures"],
        method="Diagnostic return when turning upfield toward the nearer touchline whenever the normal player "
        "would choose a shot or loft while still running toward its own goal. All other buttons come from "
        "the original hosted player reacting to play. Compare the exact same 54 initial states with the "
        "usual player and the ranked momentum prompt. Record changes in eight-second goals and possession."))
    reports = {}
    groups = {"public": [PARENT / f"screen-{i}" / "challenger" for i in (1, 2)], "separate": archived()["test"]}
    for group, folders in groups.items():
        results = []
        for folder in folders:
            cache = cached_player(folder)
            try:
                paths = [folder / f'match-{r["seed"]}.json' for r in read(folder / "verified-decisions.json")]
                results += collect(paths, group, cache, OUT, __file__)
            finally:
                cache.db.close()
                for c in cache.specialists.values():
                    c.db.close()
        ranks = {(r["seed"],r["tick"]):r for p in (reference / group).glob("seed-*.json") for r in read(p)["records"]}
        check(set(ranks) == {(r["seed"],r["tick"]) for r in results}, "Different diagnostic cases")
        totals = {name: Counter() for name in ("usual", "hosted", "turn")}
        net = Counter()
        for r in results:
            rank = ranks[r["seed"],r["tick"]]
            check(r["usual"] == rank["usual"], "Different original continuation")
            for name, values in [("usual", r["usual"]), ("hosted", rank["candidate"]), ("turn", r["candidate"])]:
                totals[name].update(values)
            delta = r["candidate"]["goals_against"] - r["usual"]["goals_against"]
            net["prevented_in_window"] += max(0,-delta)
            net["introduced_in_window"] += max(0,delta)
        reports[group] = dict(positions=len(results), totals=totals, concession_changes=net)
        save(OUT / "results.json", reports)
        print(group, len(results), [(k, v["goals_against"]) for k,v in totals.items()], net, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        engine(Path(sys.argv[2]), sys.argv[3], OUT, select_kick=exit_for("diagonally-upfield"))
    else:
        main()
