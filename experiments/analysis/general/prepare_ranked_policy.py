"""Get this same tuned Inkling checkpoint's replies to every possible ranked two-button prompt."""
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations,product
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate_inkling import DecisionCache,SCENARIO
from match_store import save
from player_context import ACTION_KEYS,KEY_TO_ACTION,system_prompt
from sampling_protocol import policy_id

SOURCE=ROOT/"runs/tinker-imitation/goal-tuned-pair-distillation"
BASE=ROOT/"runs/tinker-imitation/scout-corrected-goal-search"

if __name__=="__main__":
    out=SOURCE/"phase-context-search"
    out.mkdir(exist_ok=True)
    checkpoint=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
    system=system_prompt(12,SCENARIO,1,(BASE/"tactics.txt").read_text().strip())
    texts=[]
    for phase,strength in product(("restart","our carrier","their carrier","loose ball","support"),("clear","slight")):
        for a,b in permutations(ACTION_KEYS,2):
            texts.append(f"Phase {phase}. From past demonstrations, the {strength} preference is "
                         f"{a}={KEY_TO_ACTION[a].replace('_',' ')}. Alternative {b}={KEY_TO_ACTION[b].replace('_',' ')}.")
    cache=DecisionCache(ROOT/"runs/reliability/v03/hosted-actions.sqlite",system,checkpoint)
    try:
        with ThreadPoolExecutor(max_workers=16) as pool:
            responses=dict(zip(texts,pool.map(cache.choose,texts)))
    finally:cache.db.close()
    save(out/"ranked-responses.json",dict(policy=policy_id(checkpoint,system),system=system,keys=responses))
    print("Hosted ranked responses",len(responses),flush=True)
