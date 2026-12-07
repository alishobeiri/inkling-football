"""Attribute full-match goals and check the actual free-kick buttons on the new fixtures."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import sys

from audit_restart_outcomes import inspect
from match_store import load_match, save
from review_loft_concessions import origin
from test_restart_mark_full_transfer import OUT, SEEDS


def measure(path):
    _,_,restarts=inspect(path)
    g=load_match(path)
    rows=g["decisions"]+[dict(state=g["final_state"])]
    counts=Counter(restarts["counts"])
    starts=set()
    for i,r in enumerate(rows):
        tag=r.get("target_comparison",{})
        if tag.get("restart_mark"):
            counts["mark_choices"]+=1
            counts["changed_buttons"]+=r["reply"]!=tag["original"]
            if r["reply"]!=tag["original"]:
                from restart_mark_runner import delivery
                starts.add(delivery(rows,i))
        if i and r["state"]["score"][1]>rows[i-1]["state"]["score"][1]:
            counts["goals_against"]+=1
            counts["origin_"+origin(rows,i)["kind"]]+=1
    assert None not in starts
    counts["restarts_with_changed_button"]=len(starts)
    assert counts["goals_against"]==g["score"][1]
    return counts


if __name__=="__main__":
    stage=sys.argv[1]
    design=json.loads((OUT/"design.json").read_text())
    modes=("usual",design["candidate"],"official");result={}
    for mode in modes:
        ps=[OUT/stage/mode/f"match-{seed}.json" for seed in SEEDS[stage]]
        with ProcessPoolExecutor(max_workers=3) as pool:
            result[mode]=sum(pool.map(measure,ps),Counter())
    save(OUT/(stage+"-restart-outcomes.json"),result)
    print(result)
