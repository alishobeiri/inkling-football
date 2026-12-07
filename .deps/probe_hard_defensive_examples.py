"""Compare midfield and back-line recovery decisions from identical hard turnover states."""
from collections import Counter
from pathlib import Path
import sys

from audit_pre_receipt_motion import groups
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from learn_hard_defensive_examples import OUT
from match_store import save
from play_crowded_warning import read
import probe_incoming_receiver_policy as reactive
from recovery_examples import SYSTEM,offer


def report(records):
    totals={}
    for arm in ("current","read"):
        c=Counter()
        for r in records:
            a=r["arms"][arm]
            c.update({k:a[k] for k in ("gf","ga","box","regained","followups")})
            c["won_within_3s"]+=a["regain_tick"] is not None and a["regain_tick"]<=30
        totals[arm]=c
    a,b=totals.values()
    changed=sum(r["chosen"]!=r["tag"]["original"] for r in records)
    return dict(n=len(records),changed=changed,totals=totals,
                scored_pass=changed>=5 and b["ga"]<=a["ga"] and b["gf"]-b["ga"]>=a["gf"]-a["ga"],
                defense_gained=b["ga"]<a["ga"] or b["box"]<a["box"] or b["won_within_3s"]>a["won_within_3s"])


def main():
    fixtures=groups()
    frozen_json(OUT/"replay-design.json",dict(system=SYSTEM,groups={g:[p.name for p in fixtures[g]] for g in ("screen","second")},
        method="At the first opponent control after open-play loss in our half, compare the original button with the movement supported by nearby reference examples. Inkling selects the next native button and can reconsider while the same defender remains controlled for up to six more ticks. No future observations in either prompt. Compare up to three separated episodes per fixture across two disjoint sets of forty hard games, including all scores. Use the next twenty simulated seconds to measure goal difference, concessions, central penetration, recovery, and time to first regain. Require no extra goals against in either set, at least equal pooled goal difference, at least five changed openings in each, and improved goals against, central area access, or three-second recovery on pooled episodes for whole-match testing."))
    p=fixtures["screen"][0].parent
    cache=DecisionCache(CACHE,"",(p/"sampler-checkpoint.txt").read_text().strip())
    cfg=read(p/"features.json")["passing_target_comparison"]
    for name in ("hard_defense_rl","receipt_outlet"):
        if model:=cfg.get(name,{}).get("sampler"):
            msg=cfg[name+"_system"]
            cache.specialists[msg]=DecisionCache(CACHE,msg,model)
    try:
        seen=set();pooled=[];reports={}
        ref=set(read(OUT/"design.json")["seeds"])
        for group in ("screen","second"):
            ids={int(p.stem[6:]) for p in fixtures[group]}
            assert len(ids)==40 and not ids.intersection(seen|ref)
            seen.update(ids)
            rs=collect(fixtures[group],group,cache,OUT,__file__)
            reports[group]=report(rs)
            pooled.extend(rs)
            save(OUT/(group+".json"),reports[group])
            print(group,reports[group],flush=True)
        agg=report(pooled)
        passed=bool(agg["scored_pass"] and agg["defense_gained"] and all(v["changed"]>=5 and
                         v["totals"]["read"]["ga"]<=v["totals"]["current"]["ga"] for v in reports.values()))
        save(OUT/"replay-results.json",dict(groups=reports,pooled=agg,advance=passed))
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        reactive.HORIZON=200
        reactive.engine(Path(sys.argv[2]),sys.argv[3],OUT,SYSTEM,offer,ongoing=True,model_path=OUT/"model.json",
                        before_first_concession=False,observe_counter=True)
    else:
        main()
