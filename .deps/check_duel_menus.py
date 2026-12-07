"""Trace every button in the original prompt and measure how often it contains a saving response."""
from collections import Counter
import json
import re

from audit_running_balls import fixtures
from branch_box_approach import CACHE,PARENT,ROOT,cohort
from evaluate_inkling import DecisionCache
from learn_carrier_turn import OUT
from match_store import load_match,save
from player_context import messages_at
from tactical_context import KEYS


def original_keys(game,i):
    return re.findall(r"(?:^|\s)([^\s=]+)=",messages_at(game,i)[1]["content"])


def records(path,group,merge=False):
    name=path.name.replace("match-","seed-")
    raw=json.loads((OUT/group/name).read_text())["records"]
    extra=OUT/"original-menu"/group/name
    if merge and extra.is_file():
        lookup={r["tick"]:r for r in json.loads(extra.read_text())["records"]}
        for r in raw:
            e=lookup.get(r["tick"])
            if e:
                assert e["outcomes"]["usual"]==r["outcomes"]["usual"]
                r["outcomes"].update(e["outcomes"])
    for r in raw:
        r["outcomes"].setdefault(r["observed"],r["outcomes"]["usual"])
    return raw


def fill(paths,group,cache):
    missing=[]
    for p in paths:
        data=records(p,group,True)
        if data:
            g=load_match(p)
            if any(set(original_keys(g,r["tick"]))-set(r["outcomes"]) for r in data):
                missing.append(p)
    if missing:
        cohort(missing,group,cache,turns=True,menu=True)


def audit(paths,group):
    counts=Counter()
    for p in paths:
        data=records(p,group,True)
        if not data:
            continue
        g=load_match(p)
        for r in data:
            keys=original_keys(g,r["tick"])
            o=r["outcomes"]
            ga=o["usual"]["ga"]
            offered=min(o[k]["ga"] for k in keys)
            expanded=min(o[k]["ga"] for k in set(keys)|set(KEYS))
            counts.update(positions=1,concessions=ga,preventable_in_menu=ga-offered,
                          preventable_with_expanded_menu=ga-expanded,require_a_missing_direction=offered-expanded)
    return counts


if __name__=="__main__":
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        paths=fixtures()
        fill(paths,"train",cache)
        counts=audit(paths,"train")
        save(OUT/"original-menu"/"coverage.json",dict(matches=len(paths),counts=counts,method=
            "Replay every original displayed button and all eight directions from the same close duel. "
            "Count opponent goals within ten seconds, with the original hosted player responding afterward."))
        print(counts,flush=True)
    finally:
        cache.db.close()
