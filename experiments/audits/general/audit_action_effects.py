"""Measure which keys Inkling chooses when displayed options never expose a preference."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from action_effect_context import describe
from demonstration_context import measurements
from demonstration_scout import scores,weights
from match_store import load_match,save
from player_context import ACTION_KEYS

OUT=ROOT/"runs/tinker-imitation/action-effects/full-matches"


def audit(folder,seeds):
    counts=Counter();by_pair=defaultdict(Counter);samples={}
    cfg=json.loads((folder/"features.json").read_text())["demonstration_scout"]
    w=weights(cfg["path"],cfg["sha256"])
    paths=[folder/f"match-{s}.json" for s in seeds]
    for p in paths:
        g=load_match(p)
        assert g["finished"] and len(g["decisions"])==g["frames"]==3001
        rr=g["decisions"]
        for i,r in enumerate(rr):
            f=measurements(r["state"],rr[max(0,i-4):i])
            rank=scores(f,w).argsort()[::-1][:2]
            pair=tuple(ACTION_KEYS[j] for j in sorted(rank))
            hidden=ACTION_KEYS[rank[0]]
            k=r["reply"]
            counts["ticks"]+=1
            counts["first_displayed"]+=k==pair[0];counts["second_displayed"]+=k==pair[1]
            counts["outside_displayed"]+=k not in pair
            counts["disagrees_with_undisclosed_favorite"]+=k!=hidden
            by_pair[pair][k]+=1
            examples=samples.setdefault(pair,{})
            if k not in examples:
                text=describe(f,pair)
                assert re.findall(r"(?:^| )([1-9plhsrxRtdD])=",text)==list(pair)
                examples[k]=dict(seed=g["seed"],frame=r["frame"],prompt=text,reply=k)
    pair=max(by_pair,key=lambda p:by_pair[p].get(p[0],0)*by_pair[p].get(p[1],0))
    return dict(seeds=seeds,counts=dict(counts),same_pair_example=list(samples[pair].values())[:5],
                distinct_keys=len(set.union(*[set(c) for c in by_pair.values()])))


if __name__=="__main__":
    seeds=json.loads((OUT/"match-design.json").read_text())["seeds"]
    for name in ("before","after"):
        p=OUT/name
        if all((p/f"match-{s}.json").is_file() for s in seeds):
            report=audit(p,seeds);save(p/"choice-audit.json",report);print(name,report["counts"],flush=True)
