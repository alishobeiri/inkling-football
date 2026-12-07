"""Select a one-split marking/pressure rule without using the held-out games."""
from collections import Counter
import json
import time

import branch_runner_or_carrier as trials
from branch_return_run import collect
from evaluate_inkling import DecisionCache
from match_store import save

OUT = trials.OUT / "learned-choice"
ACTIONS = ("usual","mark","press")
FIELDS = (("covered",False),("helper",False),("exposed",False),("gap",2),("gap",3.5),("gap",5))


def action(record, rule):
    if rule is None:
        return "usual"
    field, cut, low, high = rule
    return low if record["facts"][field] <= cut else high


def measure(records, rule):
    c = Counter()
    for r in records:
        m = action(r,rule)
        row = r["outcomes"][m]
        c.update(cases=1, changed=m!="usual", **{k:row[k] for k in ("gf","ga","received","regained")})
    return c


def better(a,b):
    return (a["ga"] < b["ga"] and a["gf"] >= b["gf"] and a["regained"] >= b["regained"])


def fit(records):
    base = measure(records,None)
    rules = []
    for field, cut in FIELDS:
        left = [r for r in records if r["facts"][field] <= cut]
        if min(len(left),len(records)-len(left)) < 20:
            continue
        for l in ACTIONS:
            for h in ACTIONS:
                if l == h:
                    continue
                rule = (field,cut,l,h)
                v = measure(records,rule)
                if better(v,base):
                    rules.append(((-v["ga"],v["gf"],v["regained"],-v["received"],-v["changed"]),rule))
    return max(rules)[1] if rules else None


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    save(OUT/"design.json",dict(candidate_splits=FIELDS,actions=ACTIONS,method=(
        "Assign one native intervention to each side of a single observed feature split. Require at least "
        "20 ordinary windows on each side of a split during training. Prioritize fewer concessions, holding "
        "both goals scored and regains. Pool out-of-fold results across 5 whole-game folds and apply the same "
        "improvement threshold. Freeze the full-development rule and replay sixty separated games before "
        "building a prompt. Never fit from goal-selected replays.")))
    design = json.loads((trials.OUT/"design.json").read_text())
    deadline = time.monotonic()+1800
    while not (trials.OUT/"decision.json").exists():
        if time.monotonic()>deadline:
            raise TimeoutError("Missing fixed-role replay outcome")
        time.sleep(4)
    train = [r for f in sorted((trials.OUT/"development").glob("seed-*.json"))
             for r in json.loads(f.read_text())["records"]]
    names = sorted({r["seed"] for r in train})
    assert len(list((trials.OUT/"development").glob("seed-*.json"))) == len(design["cohorts"]["development"])
    split = {seed:i%5 for i,seed in enumerate(names)}
    tested, folds = Counter(), []
    for k in range(5):
        rule = fit([r for r in train if split[r["seed"]] != k])
        results = measure([r for r in train if split[r["seed"]] == k],rule)
        folds.append(dict(rule=rule,held_out=results))
        tested.update(results)
    rule = fit(train)
    base = measure(train,None)
    save(OUT/"development.json",dict(folds=folds,tests=tested,baseline=base,rule=rule))
    print("out of fold",tested,base,rule,flush=True)
    if rule and better(tested,base):
        cache = DecisionCache(trials.CACHE,"",(trials.PARENT/"sampler-checkpoint.txt").read_text().strip())
        try:
            reserved = collect(trials.groups()["test"],"confirmation",cache,trials.OUT,trials.__file__)
        finally:
            cache.db.close()
        original, chosen = measure(reserved,None), measure(reserved,rule)
        save(OUT/"confirmation.json",dict(rule=rule,baseline=original,chosen=chosen,passed=better(chosen,original)))
        print("held out",chosen,original,better(chosen,original),flush=True)
