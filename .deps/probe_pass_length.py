"""Check whether the real hosted checkpoint uses passing-lane facts and option order."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluate_inkling import DecisionCache,SCENARIO
from match_store import load_match,save
from pass_length import TACTICS,describe,options
from player_context import system_prompt
from sampling_protocol import policy_id
from test_clearance_heading import CACHE,SOURCE

OUT=SOURCE.parent/"pass-length";BASE=SOURCE.parent/"clearance-heading/confirmation/usual"
SYSTEM=system_prompt(12,SCENARIO,1,TACTICS)


def queries():
    unique={}
    for seed in range(8201,8221):
        game=load_match(BASE/f"match-{seed}.json")
        rows=game["decisions"]
        for i,row in enumerate(rows):
            if row["reply"] not in ("h","l"):continue
            f=options(rows,i,row["reply"])
            if not f:continue
            unique.setdefault(describe(f),dict(seed=seed,tick=i,facts=f))
    rng=random.Random(51923);cases=[]
    for k in ("l","h"):
        selected=[r for r in unique.values() if r["facts"]["usual"]==k]
        cases+=rng.sample(selected,min(24,len(selected)))
    for c in cases:
        f=c["facts"];regular=f["usual"]
        def modified(short_free):
            d=dict(f)
            for k in ("p",regular):
                clear=short_free==(k=="p")
                d[k]=dict(f[k],space=8 if clear else 1.,lane=8 if clear else 1.)
            return describe(d)
        c["queries"]={"normal":describe(f),"reverse":describe(f,True)}
        if f["p"]["receiver"]!=f[regular]["receiver"]:
            c["queries"].update(short_clear=modified(True),long_clear=modified(False))
    return cases


def sample(checkpoint):
    cases=queries();unique=sorted({txt for c in cases for txt in c["queries"].values()})
    cache=DecisionCache(CACHE,SYSTEM,checkpoint)
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:ans=dict(zip(unique,pool.map(cache.choose,unique)))
    finally:cache.db.close()
    totals=Counter()
    for c in cases:
        keys={n:ans[q] for n,q in c["queries"].items()};c["answer"]=keys
        pair={"p",c["facts"]["usual"]}
        totals.update(states=1,original_in_menu=keys["normal"] in pair,short_chosen=keys["normal"]=="p",
            same_after_reversal=keys["normal"]==keys["reverse"])
        if "short_clear" in keys:
            totals.update(different_receivers_tested=1,changes_with_lanes=keys["short_clear"]!=keys["long_clear"],
                follows_both_open_lanes=keys["short_clear"]=="p" and keys["long_clear"]==c["facts"]["usual"])
    save(OUT/"hosted-choice-audit.json",dict(policy=policy_id(checkpoint,SYSTEM),counts=totals,cases=cases,unique_requests=len(unique)))
    print(dict(totals),flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    sample((SOURCE/"sampler-checkpoint.txt").read_text().strip())
