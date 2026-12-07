"""Isolate the weight update by holding the menu, offer trigger and fixtures fixed."""
import json
import sys

from compare_clean_defenses import frozen_json
from match_analysis import score_totals
from match_store import load_match, save
from replicate_receipt_outlet import OUT, SEEDS, run
from summarize_hard_defense_rl import compare
from test_receipt_outlet_matches import GROUPS, STUDY


def measure():
    cases=[]
    groups={}
    for label,folder,seeds in [(k,STUDY/k,v) for k,v in GROUPS.items()]+[("replication",OUT/"fresh",SEEDS)]:
        stats={m:[] for m in ("usual","trained")}
        for variant in ("geometry","rl"):
            proof=json.loads((folder/variant/"verified-decisions.json").read_text())
            assert {p["seed"] for p in proof}==set(seeds) and all(p["verified_decisions"]==3001 for p in proof)
        for seed in seeds:
            games=[load_match(folder/m/f"match-{seed}.json") for m in ("geometry","rl")]
            first=None
            for before,after in zip(*(g["decisions"] for g in games),strict=True):
                assert before["state"]==after["state"]
                if before["reply"]!=after["reply"]:
                    assert before["target_comparison"]==after["target_comparison"] and after["target_comparison"]["receipt_outlet"]
                    first=dict(tick=before["frame"],before=before["action"],after=after["action"])
                    break
            if first is None:assert games[0]["final_state"]==games[1]["final_state"]
            for g,m in zip(games,stats):stats[m].append(g["score"])
            cases.append(dict(group=label,seed=seed,old=games[0]["score"],new=games[1]["score"],first=first))
        groups[label]=dict(stats={m:score_totals(v) for m,v in stats.items()},paired=compare(stats,"usual"))
    combined=dict(usual=[c["old"] for c in cases],trained=[c["new"] for c in cases])
    save(OUT/"same-prompt-weights.json",dict(groups=groups,stats={m:score_totals(v) for m,v in combined.items()},
         paired=compare(combined,"usual"),changed_matches=sum(bool(c["first"]) for c in cases),matches=cases))


if __name__=="__main__":
    mode=sys.argv[1]
    frozen_json(OUT/"weight-comparison-design.json",dict(seeds=SEEDS,method="On the first forty fixtures the new "
        "weights added one win and one goal compared with identical untrained prompts and conceded the same total. "
        "Replicate the direct weight comparison on twenty different seeds and audit the first actual disagreement. "
        "Keep this separate from promotion against the incumbent. No tuning on the replication."))
    if mode=="measure":measure()
    elif mode in ("geometry","rl"):run(mode)
    else:raise ValueError(mode)
