"""Select an interpretable movement cue on train, then test the frozen rule on distinct fixtures."""
import json
import sys
from collections import Counter
from pathlib import Path
from audit_terminal_menus import OUT
from match_store import save

THRESHOLDS = {
    "gap": [5, 10], "runner_ahead": [0, 4], "lateral_after": [0, 4], "central_cover": [1],
    "nearest_other": [5], "depth": [20], "diagonal_inward": [1],
}
def applies(facts, rule):
    return (facts[rule["feature"]] >= rule["cut"]) == rule["above"]

def result(rows, rule):
    before = Counter()
    after = Counter()
    seeds = set()
    changes = 0
    for r in rows:
        old = r["actual"]
        new = ("4" if rule["straight"] else r["diagonal"]) if applies(r["facts"], rule) else old
        if new != old:
            changes += 1
            seeds.add(r["seed"])
        for k, side in ((old, before), (new, after)):
            z = r["outcomes"][k]
            side.update(ga=z["ga"], gf=z["gf"], danger=z["danger"] is not None, regained=z["regained"] is not None)
    return dict(positions=len(rows), changed=changes, changed_games=len(seeds), before=before, after=after,
                diff={k:after[k]-v for k,v in before.items()})

def split_results(split, rule):
    return {l:result(json.loads((OUT/f"{split}-{l}.json").read_text())["records"],rule)
            for l in ("hard","medium")}

def quality(results):
    totals=Counter()
    for v in results.values():totals.update(v["diff"])
    return 10*(totals["gf"]-totals["ga"]) - 1.5*totals["danger"] + .5*totals["regained"]

if __name__ == "__main__":
    split=sys.argv[1]
    if split=="train":
        candidates=[]
        for f,cuts in THRESHOLDS.items():
            for cut in cuts:
                for above in (True,False):
                    for straight in (True,False):
                        rule=dict(feature=f,cut=cut,above=above,straight=straight)
                        v=split_results(split,rule)
                        if sum(x["changed"] for x in v.values())<20 or v["hard"]["changed_games"]<6:continue
                        if any(x["diff"]["ga"]>0 for x in v.values()):continue
                        candidates.append((quality(v),rule,v))
        score,rule,results=max(candidates,key=lambda r:r[0])
        save(OUT/"recovery-rule.json",dict(rule=rule,train=results,score=score,
            check="Keep only if combined concessions do not increase on each independent split and score-weighted outcomes improve on tune and reserve."))
        print(rule,results)
    else:
        rule=json.loads((OUT/"recovery-rule.json").read_text())["rule"]
        results=split_results(split,rule)
        passed=quality(results)>0 and sum(r["diff"]["ga"] for r in results.values())<=0
        save(OUT/f"{split}-validation.json",dict(rule=rule,results=results,passed=passed))
        print(split,passed,results)
