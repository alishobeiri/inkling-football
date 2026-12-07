"""Evaluate the open-play passing incentive on the same completed matches for both policies."""
import argparse
from collections import Counter
import json
from pathlib import Path

from match_analysis import goal_rates, match_result_rank
from match_store import load_match, save
from passing_reward import passing_stats


def aggregate(folder, seeds):
    totals = Counter()
    for seed in seeds:
        game = load_match(folder / f"match-{seed}.json")
        assert game["finished"] and game["seed"] == seed and game["frames"] == 3001
        us,them = game["score"]
        totals.update(passing_stats(game))
        totals.update(wins=int(us>them), draws=int(us==them), losses=int(us<them),
                      clean_sheets=int(them==0), goals_against=them, goals_for=us)
    return dict(totals)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline",type=Path)
    p.add_argument("candidate",type=Path)
    p.add_argument("--seeds",nargs="+",type=int,required=True)
    p.add_argument("--output",type=Path)
    args = p.parse_args()
    seeds = sorted(set(args.seeds))
    if len(seeds) != len(args.seeds):
        p.error("Use distinct seeds")
    reference = aggregate(args.baseline,seeds)
    candidate = aggregate(args.candidate,seeds)
    result = dict(seeds=seeds, reference=str(args.baseline), candidate=str(args.candidate),
                  before=reference, after=candidate,
                  reference_rates=goal_rates(reference), candidate_rates=goal_rates(candidate),
                  promote_passing_change=match_result_rank(candidate)>match_result_rank(reference))
    if args.output:
        save(args.output,result)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
