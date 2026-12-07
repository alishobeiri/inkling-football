"""Test the usual hosted momentum prompt only when the running line points between our posts."""
import sys
from pathlib import Path

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from goalward_kick_context import choose_kick, offer
from goalward_trajectory import crosses_between_posts
from hard_eval_metrics import comparison
from hard_evals import TRIALS, check, read
from match_store import save
from test_counterattack_outlet_context import cached_player
from test_kicks_while_running_at_our_goal import PARENT, engine


OUT = PARENT / "goal-line-intersection-full-development"


def eligible(s, original):
    return original in ("h","s") and crosses_between_posts(s) and offer(s,original)


def select(s, original, choose, rank_on_split):
    if not eligible(s,original):
        return original,None
    return choose_kick(s, original, choose, rank_on_split=rank_on_split, describe_loft=True)


def main():
    learned = read(PARENT / "learned-goalward-exits/ranking.json")
    check(learned["selected"] == "run aimed between posts", "Different rule selected in training")
    OUT.mkdir(exist_ok=True)
    blocks = read(PARENT / "design.json")["screen"]
    frozen_json(OUT / "design.json", dict(fixtures=blocks, rule=learned["selected"],
        method="Use the hosted momentum and keeper prompt only if the ball's position and current outfielder "
        "velocity project between our two posts. The gate was selected using native action returns on 100 "
        "separate archived Hard games. In the 40 public development fixtures compare every match through full "
        "time against the incumbent. Each changed native suffix is rerun with identical inputs and must "
        "reproduce every observation. Held action-rule performance and actual full-match scores are recorded separately."))
    records = []
    for i,seeds in enumerate(blocks,1):
        folder = PARENT / f"screen-{i}" / "current"
        cache = cached_player(folder)
        try:
            records.extend(collect([folder/f"match-{s}.json" for s in seeds],"public",cache,OUT,__file__))
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
    check(len(records)==40 and all(r["decisions"]==3001 for r in records), "Missing or incomplete matches")
    card = comparison(records)
    save(OUT / "scorecard.json", card)
    print(card["totals"], card["passed"], flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        engine(Path(sys.argv[2]), sys.argv[3], OUT, ranked=True, select_kick=select, full_match=True, eligible=eligible)
    else:
        main()
