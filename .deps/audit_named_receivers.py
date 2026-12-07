"""Check exactly the shirts the revised match prompt would name on unseen archived games."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json

from audit_pass_targets import receiving_shirt
from fit_pass_destination import OUT, PROJECT, fixtures
from match_store import load_match, save
from opponent_receiver import weights
from pass_destination import briefing, forecast


@lru_cache(maxsize=1)
def config():
    fitted = json.loads((OUT/"validation.json").read_text())["config"]
    counter = json.loads((PROJECT/"calibration.json").read_text())["config"]
    return dict(fitted,counter=counter)


def inspect(path):
    g = load_match(path)
    cfg = config()
    g["features"] = dict(g["features"],pass_destination=cfg)
    rows = g["decisions"]
    counts = Counter(matches=1)
    example = None
    for i,r in enumerate(rows[:-140]):
        cue = briefing(g,i)
        if cue is None:
            continue
        counts["menus"] += 1
        key = r["reply"]
        assert key in cue[1]
        shirt, confidence, _, old = forecast(rows,i,key,weights(cfg["path"],cfg["sha256"]))
        if confidence < .5:
            continue
        actual = receiving_shirt(rows,i)
        counts.update(named=1, received=actual is not None, correct=shirt==actual, original_correct=old==actual)
        if shirt!=old:
            counts.update(changed=1, changed_correct=shirt==actual, superseded_correct=old==actual)
        if example is None:
            example = dict(seed=g["seed"],frame=i,prompt=cue[0],button=key,old=old,forecast=shirt,actual=actual)
    return counts, example


if __name__ == "__main__":
    paths = fixtures()
    counts = Counter()
    examples = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for part,example in pool.map(inspect,paths):
            counts.update(part)
            if example:
                examples.append(example)
    save(OUT/"named-at-risk.json",dict(counts=counts,examples=examples))
    print(counts)
