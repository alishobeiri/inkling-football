"""Measure actual hosted choices against paired reactive simulator outcomes from held-out hard matches."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import time

from audit_first_hard_concessions import folders
from collect_reactive_outlets import OUT
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from fit_reactive_outlet_policy import shaped
from match_store import load_match,save
from passing_target_comparison import read,prompt
from test_receipt_outlet_matches import player,STUDY


def main():
    frozen_json(STUDY/"held-menu-design.json",dict(method="Evaluate each frozen menu with the actual hosted model on "
        "identical held-out starts. Retrieve the subsequent fifteen-second reactive return for the key it selects. Include "
        "all sampled starts; if there is no offer use the incumbent's saved key. Advance the additional probability text "
        "to full matches if it changes a decision relative to the coaching text alone, has no more goals conceded than "
        "both coaching and the incumbent and improves goal difference over either, or improves shaped return over both "
        "with equal goal difference and no extra concessions."))
    odds=STUDY/"likelihoods/calibration.json";opts=STUDY/"fit-results.json"
    while not odds.exists() or not opts.exists():time.sleep(2)
    values=json.loads((STUDY/"field-value.json").read_text())
    modes=["usual","geometry","coached","learned"]
    if json.loads((STUDY/"likelihoods/heads.json").read_text()):modes.append("calibrated")
    configs={m:json.loads((player(m)/"features.json").read_text())["passing_target_comparison"] for m in modes}
    cp=(player("usual")/"sampler-checkpoint.txt").read_text().strip()
    cache=DecisionCache(CACHE,"",cp)
    def score(path):
        g=load_match(path);rows=g["decisions"]
        records=json.loads((OUT/"recent"/path.name.replace("match-","seed-")).read_text())["records"]
        result=[]
        for r in records:
            i=r["tick"];key=r["usual"];answers={"usual":key};menus={}
            for mode in modes[1:]:
                cfg=configs[mode];txt,tag=read(rows,i,key,cfg)
                if tag is None:answers[mode]=key;continue
                assert tag["receipt_outlet"]=="receipt" and tag["original"]==key
                a,b=prompt(cfg,tag,txt)
                pick=cache.choose(b["content"],a["content"])
                assert pick in (key,"p")
                answers[mode]=pick;menus[mode]=txt
            outcomes={m:r["arms"]["pass" if k=="p" else "usual"] for m,k in answers.items()}
            summaries={m:{**{k:o[k] for k in ("gf","ga","own_half_loss","outlet","progress")},
                          "reward":shaped(o,values)} for m,o in outcomes.items()}
            result.append(dict(seed=r["seed"],tick=i,original=key,answers=answers,outcomes=summaries,menus=menus))
        return result
    paths=[p for d in folders()["recent"] for p in sorted(d.glob("match-*.json"))]
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:rows=[r for batch in pool.map(score,paths) for r in batch]
    finally:cache.db.close()
    stats={m:Counter() for m in modes}
    for r in rows:
        for m,k in r["answers"].items():
            stats[m].update(r["outcomes"][m]);stats[m].update(n=1,pass_choices=k=="p",menus=m in r["menus"])
    passed=False
    diffs=sum("calibrated" in r["answers"] and r["answers"]["coached"]!=r["answers"]["calibrated"] for r in rows)
    if diffs:
        c=stats["calibrated"];refs=[stats[m] for m in ("usual","coached")]
        margin=lambda v:v["gf"]-v["ga"]
        passed=(all(c["ga"]<=v["ga"] and margin(c)>=margin(v) for v in refs) and
                (any(margin(c)>margin(v) for v in refs) or all(c["reward"]>v["reward"] for v in refs)))
    save(STUDY/"held-menus.json",dict(advance_probabilities=passed,changed_vs_coaching=diffs,stats=stats,matches=rows))
    print("Held-out menus",stats,"advance",passed,flush=True)


if __name__=="__main__":main()
