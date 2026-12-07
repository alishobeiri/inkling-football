"""Batch exact hosted requests likely to recur in two medium defensive prompt tests."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate_inkling import DecisionCache
from match_store import load_match
from box_defense import messages as box
from defensive_choice import messages as unranked


if __name__=="__main__":
    folder=Path(sys.argv[1]);cfg=json.loads((folder/"features.json").read_text());counts=Counter()
    fn=box if "box_defense" in cfg else unranked
    for seed in range(1701,1721):
        g=load_match(folder.parent/f"match-{seed}.json");g["features"]=cfg
        for i in range(len(g["decisions"])):
            messages=fn(g,i)
            if messages is not None:counts[(messages[0]["content"],messages[-1]["content"])]+=1
    cache=DecisionCache(ROOT/"runs/reliability/v03/hosted-actions.sqlite","")
    def sample(item):
        (system,text),_=item
        return cache.choose(text,system)
    try:
        with ThreadPoolExecutor(max_workers=14) as pool:
            chosen=Counter(pool.map(sample,counts.most_common(1000)))
        print(folder.name,len(counts),"distinct observed contexts; completed",sum(chosen.values()),flush=True)
    finally:cache.db.close()
