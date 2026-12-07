"""Summarize paired full-match outcomes and actual uses of the two pressure buttons."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from match_store import load_match, save
from pressure_controls import PRESSURE_KEYS


def summarize(paths):
    scores = {}
    action_counts = Counter()
    for path in paths:
        game = load_match(path)
        assert game["finished"] and game["frames"] == 3001
        scores[game["seed"]] = game["score"]
        action_counts.update(r["action"] for r in game["decisions"])
    wins = sum(a>b for a,b in scores.values())
    draws = sum(a==b for a,b in scores.values())
    return scores, dict(wins=wins, draws=draws, losses=len(scores)-wins-draws,
                        goals_for=sum(a for a,b in scores.values()), goals_against=sum(b for a,b in scores.values()),
                        clean_sheets=sum(b==0 for a,b in scores.values()), clean_wins=sum(a>0 and b==0 for a,b in scores.values()),
                        pressure_buttons={label:action_counts[label] for label in PRESSURE_KEYS.values()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", type=Path)
    parser.add_argument("plans", nargs="+")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    design = json.loads((args.track/"comparison.json").read_text())
    seeds=design["cohort"]
    folders={"original":args.track/design["reference"], **{n:args.track/n for n in args.plans}}
    completed=[s for s in seeds if all((f/f"match-{s}.json").exists() for f in folders.values())]
    scores={}; stats={}
    for name,folder in folders.items():
        scores[name],stats[name] = summarize([folder/f"match-{s}.json" for s in completed])
    result=dict(seeds=completed, complete=completed==seeds, outcomes=stats,
                paired=[dict(seed=s, scores={n:v[s] for n,v in scores.items()}) for s in completed])
    print(json.dumps(dict(completed=len(completed), **stats),indent=2))
    if args.save:
        if not result["complete"]:
            parser.error("Only a complete paired cohort may be published.")
        save(args.track/"results.json",result)
