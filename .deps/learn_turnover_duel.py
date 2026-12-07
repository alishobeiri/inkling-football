"""Learn a small state-dependent action ranking from paired native returns."""
from collections import defaultdict
from itertools import product
import json

from compare_clean_defenses import frozen_json
from match_store import save
from probe_turnover_duel import ARMS, GROUPS, HORIZON, OUT
from score_turnover_duel import totals

SPLITS=[("all",0),("behind",0.5),("gap",2.5),("gap",4),("depth",18),("support_lead",4)]
OUTCOME="Goal difference over six seconds + 0.25 for a five-tick regain - 0.12 times the fraction under deep central opponent control."


def group_records(group):
    records=[]
    for seed in GROUPS[group]:
        g=json.loads((OUT/group/f"match-{seed}.json").read_text())
        records.extend(dict(r,seed=seed) for r in g["records"])
    return records


def value(outcome):
    return outcome["gf"]-outcome["ga"]+.25*(outcome["regain"] is not None)-.12*outcome["box_ticks"]/HORIZON


def branch(rule,event):
    key, threshold=rule["split"]
    if key=="all":
        return 0
    x=event["helper_gap"]-event["gap"] if key=="support_lead" else event[key]
    return int(x>=threshold)


def predict(rule,r):
    return rule["arms"][branch(rule,r["event"])]


def lift(rule,records):
    return sum(value(r["outcomes"][predict(rule,r)])-value(r["outcomes"]["usual"]) for r in records)


def fit(records):
    candidates=[]
    for split in SPLITS:
        for arms in product(ARMS,repeat=2):
            if arms[0]==arms[1] and split[0]!="all" or split[0]=="all" and arms[0]!=arms[1]:
                continue
            rule=dict(split=list(split),arms=list(arms))
            leaves=defaultdict(list)
            for r in records:
                leaves[branch(rule,r["event"])].append(r)
            if any(len(leaf)<12 or len({r["seed"] for r in leaf})<5 for leaf in leaves.values()):
                continue
            if len(leaves)<2 and split[0]!="all":
                continue
            if any(sum(r["outcomes"][predict(rule,r)]["ga"]-r["outcomes"]["usual"]["ga"] for r in leaf)>0 for leaf in leaves.values()):
                continue
            n=sum(predict(rule,r)!="usual" for r in records)
            candidates.append((lift(rule,records) - (.4 if split[0]!="all" else 0),-n,rule))
    return max(candidates,key=lambda item:item[:2])[2] if candidates else dict(split=["all",0],arms=["usual","usual"])


if __name__=="__main__":
    frozen_json(OUT/"conditional-design.json",dict(splits=[list(s) for s in SPLITS],
        reward=OUTCOME, split_penalty=.4, minimum_leaf_windows=12, minimum_leaf_games=5,arms=list(ARMS),
        gate="Fit on the development games only. Require positive leave-one-match-out development return and positive held-out paired return, more held-out regains, and no extra held-out goals against before full-match qualification."))
    dev=group_records("development")
    rule=fit(dev)
    oof=0
    for seed in GROUPS["development"]:
        train=[r for r in dev if r["seed"]!=seed]
        test=[r for r in dev if r["seed"]==seed]
        oof+=lift(fit(train),test)
    frozen_json(OUT/"conditional-policy.json",dict(rule=rule,dev_lift=lift(rule,dev),dev_held_match_lift=oof))
    held=group_records("confirmation")
    results={name:totals([r["outcomes"][predict(rule,r) if name=="learned" else "usual"] for r in held]) for name in ("usual","learned")}
    a,b=results["usual"],results["learned"]
    held_lift=lift(rule,held)
    passed=oof>0 and held_lift>0 and b["recoveries"]>a["recoveries"] and b["ga"]<=a["ga"]
    out=dict(rule=rule,development_oof_return=round(oof,4),held_return_gain=round(held_lift,4),held=results,qualified=passed)
    save(OUT/"conditional-results.json",out)
    print(json.dumps(out,indent=2))
