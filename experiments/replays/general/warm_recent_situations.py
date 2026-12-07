"""Warm only exact prompts seen in completed development games using the candidate's own checkpoint."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate_inkling import DecisionCache,SCENARIO
from match_store import load_match
from player_context import system_prompt

if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("folders",type=Path,nargs="+")
    parser.add_argument("--limit",type=int,default=1100)
    args=parser.parse_args()
    runs=ROOT/"runs/tinker-imitation"
    base=runs/"scout-corrected-goal-search"
    counts=Counter();policies=[]
    for folder in args.folders:
        cfg=json.loads((folder/"features.json").read_text())
        if "kick_memory" in cfg:
            from kick_memory import messages as fn
        elif "ground_reception" in cfg:
            from reception_context import messages as fn
        else:
            from demonstration_scout import messages as fn
        system=system_prompt(12,SCENARIO,1,(folder/"tactics.txt").read_text().strip())
        policies.append((cfg,system,fn))
    checkpoints={(folder/"sampler-checkpoint.txt").read_text().strip() for folder in args.folders}
    assert len(checkpoints)==1
    for seed in [*range(42,70),*range(1701,1721)]:
        g=load_match(base/f"match-{seed}.json")
        for cfg,system,fn in policies:
            g["features"]=cfg;g["system_prompt"]=system
            for i in range(len(g["decisions"])):
                msg=fn(g,i)
                if msg:
                    counts[(msg[0]["content"],msg[-1]["content"])]+=1
    cache=DecisionCache(ROOT/"runs/reliability/v03/hosted-actions.sqlite","",checkpoints.pop())
    def sample(item):
        (system,prompt),_=item
        return cache.choose(prompt,system)
    try:
        with ThreadPoolExecutor(max_workers=12) as pool:
            checked=Counter(pool.map(sample,counts.most_common(args.limit)))
        print(len(counts),"observed,",sum(checked.values()),"exact situations checked",flush=True)
    finally:cache.db.close()
