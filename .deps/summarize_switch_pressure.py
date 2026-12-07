"""Combine the prespecified pairs with the fresh medium block, keeping replay-matched regain times."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from audit_turnover_steps import events, totals
from match_analysis import score_totals
from match_store import load_match, save
from test_switch_pressure import metrics, recoveries
from verify_switch_pressure import OUT


def block(folders, seeds):
    modes = ("switch_only","pressure")
    plays, score, first_steps = {}, {}, {}
    for mode in modes:
        records, scores, turns = [], [], []
        for seed in seeds:
            g = load_match(folders[mode]/f"match-{seed}.json")
            turns.extend(events(g))
            records.extend(recoveries(g,mode))
            scores.append(g["score"])
        plays[mode] = {(e["seed"],e["frame"],e["state_hash"]):e for e in records}
        score[mode] = scores
        first_steps[mode] = totals(turns)
    shared = sorted(plays["pressure"].keys() & plays["switch_only"].keys())
    result = {m:dict(score=score_totals(score[m]),regains=metrics([plays[m][k] for k in shared]),
                     first_steps=first_steps[m]) for m in modes}
    return result, score, {m:[plays[m][k] for k in shared] for m in modes}


def main():
    fresh = Path(json.loads((OUT/"fresh-medium.json").read_text())["folder"])
    assert (fresh/"native-replay-audit.txt").exists()
    first = json.loads((OUT/"comparison.json").read_text())["seeds"]
    last = json.loads((fresh/"frozen.json").read_text())["seeds"]
    assert not set(first) & set(last)
    combined_scores, combined_plays = defaultdict(list), defaultdict(list)
    results = {}
    for name, folders, seeds in [
            ("paired60",dict(switch_only=OUT/"switch_only",pressure=OUT/"pressure"),first),
            ("fresh20",dict(switch_only=fresh/"paired-switch-only",pressure=fresh),last)]:
        r, scores, plays = block(folders,seeds)
        results[name] = r
        for m in scores:
            combined_scores[m].extend(scores[m])
            combined_plays[m].extend(plays[m])
    results["all80"] = {m:dict(score=score_totals(sc), matched_regains=metrics(combined_plays[m]))
                        for m,sc in combined_scores.items()}
    all_seeds = first + last
    sums = np.zeros((len(all_seeds),2))
    for a,b in zip(combined_plays["switch_only"],combined_plays["pressure"],strict=True):
        assert (a["seed"],a["frame"]) == (b["seed"],b["frame"])
        if "full time" in (a["end"],b["end"]):
            continue
        si = all_seeds.index(a["seed"])
        sums[si] += [((b["regain_ticks"] or 100)-(a["regain_ticks"] or 100))/10,1]
    rng = np.random.default_rng(152960)
    sample = sums[rng.integers(0,len(all_seeds), size=(10000,len(all_seeds)))].sum(1)
    ratios = sample[sample[:,1]>0,0] / sample[sample[:,1]>0,1]
    results["paired_average_time_difference"] = dict(estimate=sums[:,0].sum()/sums[:,1].sum(),
         percentile_interval_95=np.quantile(ratios,[.025,.975]).tolist(),cases=int(sums[:,1].sum()),
         games_with_cases=int((sums[:,1]>0).sum()),description="Pressure minus switch-only in seconds. "
             "Cap failed recoveries at ten seconds and resample whole paired fixtures.")
    save(OUT/"medium-summary.json",results)
    for group in ("fresh20","all80"):
        print(group, results[group],flush=True)


if __name__ == "__main__":
    main()
