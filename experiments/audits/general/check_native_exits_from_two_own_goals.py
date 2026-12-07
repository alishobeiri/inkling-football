"""Check whether turning instead of kicking can physically avert two observed own goals."""
from pathlib import Path
import sys

from branch_return_run import collect
from goalward_kick_context import offer
from hard_evals import read
from match_store import save
from test_counterattack_outlet_context import cached_player
from test_kicks_while_running_at_our_goal import PARENT, engine

OUT = PARENT / "goalward-kick-replays" / "forced-native-exits"
CASES = {818018037: 484, 1724212606: 1204}


def exit_for(mode):
    def force(s, original, _choose, rank_on_split=False):
        if not offer(s, original):
            return original, None
        outward = s["ball"][1] < 0
        if mode == "toward-touchline":
            key = "8" if outward else "2"
        else:
            key = "9" if outward else "3"
        return key, ["forced diagnostic"]
    return force


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        path, mode = Path(sys.argv[2]), sys.argv[3]
        engine(path, mode, OUT, select_kick=exit_for(mode), selected_ticks=[CASES[int(path.stem[6:])]])
    else:
        OUT.mkdir(exist_ok=True)
        totals = {}
        for mode in ("diagonally-upfield", "toward-touchline"):
            results = []
            for seed in CASES:
                path = next(PARENT.glob(f"screen-*/challenger/match-{seed}.json"))
                cache = cached_player(path.parent)
                try:
                    results += collect([path], mode, cache, OUT, __file__)
                finally:
                    cache.db.close()
                    for client in cache.specialists.values():
                        client.db.close()
            totals[mode] = {r["seed"]: dict(usual=r["usual"], forced=r["candidate"]) for r in results}
            save(OUT / "results.json", totals)
            print(mode, [(r["seed"],r["usual"]["goals_against"],r["candidate"]["goals_against"]) for r in results], flush=True)
