"""Freeze the hosted checkpoint's actual one-token responses for every possible two-action description."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from choice_context import description
from evaluate_inkling import DecisionCache, SCENARIO
from match_store import digest,save
from player_context import ACTION_KEYS,system_prompt
from sampling_protocol import policy_id

SOURCE=ROOT/"runs/tinker-imitation/goal-tuned-pair-distillation"
OUT=SOURCE/"on-policy-outcomes"

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    cfg=json.loads((SOURCE/"features.json").read_text())["unordered_choices"]
    s=system_prompt(12,SCENARIO,1,(SOURCE/"tactics.txt").read_text().strip())
    checkpoint=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
    table={}
    for a,b in combinations(ACTION_KEYS,2):
        pair=a+b
        phrases=cfg["trees"][pair]["descriptions"].values() if pair in cfg["trees"] else ["Use the better play for the current touch."]
        for phrase in phrases:
            table[description(pair,phrase)]=pair
    cache=DecisionCache(ROOT/"runs/reliability/v03/hosted-actions.sqlite",s,checkpoint)
    try:
        with ThreadPoolExecutor(max_workers=12) as pool:
            keys=dict(zip(table,pool.map(cache.choose,table)))
    finally:cache.db.close()
    assert all(k in ACTION_KEYS for k in keys.values())
    save(OUT/"responses.json",dict(policy=policy_id(checkpoint,s),system=s,
         feature_digest=digest((SOURCE/"features.json").read_text()),keys=keys,pairs=table))
    print("Frozen hosted responses",len(keys),flush=True)
