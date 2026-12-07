"""Qualify the passing checkpoint on the clean-win objective and score the same seeds with the prior policy."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from match_analysis import score_totals
from match_store import load_match, save
from passing_reward import passing_stats
from qualify_defensive_trials import CACHE, LADDER, qualification
from qualify_inkling import run, start, twenty_clean_wins
from test_recent_play import play

OUT = ROOT / "runs/tinker-imitation/concession-risk/pass-length/adapter"
SOURCE = OUT / "matches/trained"


def main():
    comparison = json.loads((OUT / "matches.json").read_text())
    model = comparison["trained"]
    assert all(model["clean_wins"] > v["clean_wins"] and model["goals_against"] < v["goals_against"]
               and model["wins"] >= v["wins"]-1 for k,v in comparison.items() if k != "trained")
    save(OUT/"goals-qualification-design.json", dict(primary="20 full clean wins on previously unused medium seeds before hard.",
         reason="The passing experiment missed a separate style target by one completion. The trained player recorded more clean wins and conceded fewer goals than both full-match comparisons. Use one new frozen cohort for the primary goal."))
    registered = [p.parent for p in (LADDER/"medium").glob("*/frozen.json")
                  if json.loads(p.read_text())["source"] == str(SOURCE)]
    assert len(registered) <= 1
    folder = registered[0] if registered else start(SOURCE,"medium")
    seeds = json.loads((folder/"frozen.json").read_text())["seeds"]
    print(folder, flush=True)
    split = "fresh-comparison"
    (OUT/split/"usual").mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        prior = [pool.submit(play, ("effective",OUT,split,s,"usual")) for s in seeds]
        if not (folder/"result.json").exists():
            run(folder, CACHE)
        old = [job.result() for job in prior]
    fresh = json.loads((folder/"result.json").read_text())
    result = dict(previous=score_totals(old), trained=score_totals(fresh["scores"]), previous_scores=old,
                  trained_scores=fresh["scores"], seeds=seeds, source=str(folder))
    tally = Counter()
    for s in seeds:
        tally.update(passing_stats(load_match(folder/f"match-{s}.json")))
    result["trained_passing"] = tally
    save(OUT/split/"result.json",result)
    if fresh["passed"] and twenty_clean_wins(fresh["scores"]):
        qualification(folder,"hard")
    subprocess.run(["/Users/alishobeiri/anaconda3/bin/python", "plot_win_rate.py",str(LADDER),
                    str(ROOT/"runs/charts/fresh-medium-progress.png"),"--fresh-tests-only"],cwd=ROOT,check=True)
    print(result["previous"], result["trained"], flush=True)


if __name__ == "__main__":
    main()
