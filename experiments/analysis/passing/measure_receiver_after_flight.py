"""Evaluate a runner forecast after three observed ticks of ball flight on fresh archived fixtures."""
from pathlib import Path
from statistics import median
from concurrent.futures import ProcessPoolExecutor

from check_uncovered_incoming_receivers import PARENT, one
from compare_clean_defenses import frozen_json
from hard_evals import check, read
from match_store import save


OUT = PARENT / "incoming-pass-after-three-ticks"


def main():
    OUT.mkdir(exist_ok=True)
    prior = read(PARENT / "incoming-pass-coverage/design.json")["source"]
    # These disjoint seeds were reserved for a different question about our own kicks. Their opponent
    # releases have not been used to choose the forecast or the three-tick observation delay.
    fixtures = read(PARENT / "learned-goalward-exits/design.json")["fixtures"]["held"]
    groups = [fixtures[:30], fixtures[30:]]
    reserved = {s for v in prior.values() for s in v}
    ids = [int(Path(f).stem[6:]) for f in fixtures]
    check(len(set(ids)) == 60 and not set(ids).intersection(reserved), "Overlapping receiver fixtures")
    frozen_json(OUT / "design.json", dict(fixtures=groups, method="Use a frozen ball-in-flight forecast with age "
        "set to three ticks. Require the ball to remain loose from release to the current decision. Compare with "
        "the previous immediate forecast on the same 60 unseen archived Hard fixtures. Use its identical runner, "
        "arrival, confidence and eligibility criteria. Count every alert, including unresolved balls. In each "
        "set of 30 require 15 alerts, at least 70 percent correct names, ten correct with >=0.5 s to spare, "
        "and at least as many correct names as the simpler trajectory projection on the same alerts."))
    result = {}
    for label, paths in enumerate(groups, 1):
        result[label] = {}
        for age in (0,3):
            args = [(Path(p).parent,int(Path(p).stem[6:]),age) for p in paths]
            with ProcessPoolExecutor(2) as pool:
                rows = [r for group in pool.map(one, args) for r in group]
            hits = [r for r in rows if r["actual"] == 11+r["runner"]]
            early = sum(r["observed_ticks"]>=5 for r in hits)
            near = sum(r["actual"]==r["geometry"] for r in rows)
            score = dict(alerts=len(rows), correct=len(hits), early=early, geometry_correct=near,
                         median_seconds=median([r["observed_ticks"]/10 for r in hits]) if hits else None,
                         passed=len(rows)>=15 and len(hits)>=.70*len(rows) and early>=10 and len(hits)>=near)
            save(OUT / f"group-{label}-age-{age}.json", rows)
            result[label][age] = score
            print(label, age, score, flush=True)
    save(OUT / "results.json", result)


if __name__ == "__main__":
    main()
