"""Reuse exact forecast prompts observed in development before playing fresh matches."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_inkling import DecisionCache
from match_store import load_match

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receiver", action="store_true")
    args = parser.parse_args()
    runs = ROOT / "runs/tinker-imitation"
    if args.receiver:
        from receiver_defense_context import messages
        candidate, feature, control = runs / "opponent-pass-forecast", "receiver_defense", "nearest"
    else:
        from forecast_defense_context import messages
        candidate, feature, control = runs / "opponent-ball-forecast", "forecast_defense", "velocity"
    configs = [json.loads((candidate / name / "features.json").read_text()) for name in (control, "learned")]
    system = configs[0][feature]["system"]
    assert configs[1][feature]["system"] == system
    counts = Counter()
    for seed in [*range(42, 70), *range(1701, 1721)]:
        game = load_match(runs / "scout-corrected-goal-search" / f"match-{seed}.json")
        for config in configs:
            game["features"] = config
            for i in range(len(game["decisions"])):
                prompt = messages(game, i)
                if prompt:
                    counts[prompt[-1]["content"]] += 1
    checkpoint = (runs / "goal-tuned-pair-distillation/sampler-checkpoint.txt").read_text().strip()
    cache = DecisionCache(ROOT / "runs/reliability/v03/hosted-actions.sqlite", system, checkpoint)
    try:
        with ThreadPoolExecutor(max_workers=12) as pool:
            completed = Counter(pool.map(cache.choose, (s for s, _ in counts.most_common(1100))))
        print(len(counts), "distinct observed forecast prompts,", sum(completed.values()), "checked", flush=True)
    finally:
        cache.db.close()
