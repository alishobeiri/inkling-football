"""Attribute full-match goals and penalty-area entries to continuous attacking-half turnovers."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import sys

from fit_counterattack_actions import OUT
from match_store import load_match,save
from measure_counters_after_attacking_turnover import measure
from review_loft_concessions import origin


def one(path):
    events=measure(path)
    g=load_match(path)
    offers=[r for r in g["decisions"] if r.get("target_comparison",{}).get("counterattack")]
    counts=Counter(matches=1,turnovers=len(events),box_entries=sum(e["box_entry"] for e in events),
        counter_goals=sum(e["conceded"] for e in events),conceded=g["score"][1],
        offers=len(offers),changed=sum(r["reply"]!=r["target_comparison"]["original"] for r in offers))
    rows=g["decisions"]+[dict(state=g["final_state"])]
    for t in range(1,len(rows)):
        if rows[t]["state"]["score"][1]>rows[t-1]["state"]["score"][1]:
            category=origin(rows,t)["kind"]
            counts[f"goal_origin_{category}"]+=1
    assert counts["counter_goals"]<=counts["conceded"]
    return counts


if __name__=="__main__":
    name,stage=sys.argv[1:]
    root=OUT/name
    design=json.loads((root/"design.json").read_text())
    report={}
    for mode in ("usual",name):
        paths=[root/stage/mode/f"match-{n}.json" for n in design["seeds"][stage]]
        assert all(p.is_file() for p in paths)
        total=Counter()
        with ProcessPoolExecutor(max_workers=3) as pool:
            for r in pool.map(one,paths):
                total.update(r)
        report[mode]=total
    save(root/(stage+"-counter-sources.json"),dict(results=report,method=
        "Count each opponent possession after the last own controlled ball in the attacking half. Follow "
        "until regain, stoppage or 15 seconds. Count at most one penalty-area entry and goal per possession."))
    print(report)
