"""Pool the independent paired medium tests played after the selective warning was frozen."""
from itertools import chain
import json

from fit_pass_counter_risk import OUT
from match_analysis import score_totals
from match_store import save


def read(path):
    return json.loads(path.read_text())


if __name__ == "__main__":
    from pathlib import Path
    fresh = Path(read(OUT/"full-matches/full-decision.json")["qualification"])
    comparison = read(fresh/"paired-switch-only/comparison.json")
    def pairs(stage,seeds,old,new):
        return [dict(stage=stage,seed=s,usual=a,warning=b) for s,a,b in zip(seeds,old,new,strict=True)]
    groups = [pairs("fresh",comparison["seeds"],comparison["incumbent_scores"],comparison["current_scores"])]
    for cohort in ("coaching/full-matches","protect-lead"):
        folder = OUT/cohort
        matches = read(folder/"development.json")
        seeds = read(folder/"full-design.json")["stages"]["development"]
        groups.append(pairs(cohort,seeds,matches["original"]["scores"],matches["uncoached"]["scores"]))
    rows = list(chain.from_iterable(groups))
    assert len(rows)==len({r["seed"] for r in rows})==60
    totals = {name:score_totals([r[name] for r in rows]) for name in ("usual","warning")}
    changed = [r for r in rows if r["usual"]!=r["warning"]]
    save(OUT/"frozen-warning-comparison.json",dict(matches=len(rows), totals=totals, changed_scores=changed, pairs=rows))
    print(totals, len(changed))
