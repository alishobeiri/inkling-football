"""Measure Inkling's own decisions against held-out demonstrator actions."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate_inkling import DecisionCache, SCENARIO
from match_store import save
from player_context import system_prompt


def evaluate(folder):
    checkpoint = (folder/"sampler-checkpoint.txt").read_text().strip()
    system = system_prompt(12,SCENARIO,1,(folder/"tactics.txt").read_text().strip())
    validation = json.loads((folder/"demonstration-audit.json").read_text())["validation"]
    examples = json.loads((folder/"examples.json").read_text())
    texts = sorted(set(validation) | {e[-2]["content"] for e in examples})
    path = ROOT/"runs/reliability/v03/hosted-actions.sqlite"
    caches = {name:DecisionCache(path,system,model) for name,model in [("trained",checkpoint),("untuned",None)]}
    try:
        result = {}
        with ThreadPoolExecutor(max_workers=12) as workers:
            for name,cache in caches.items():
                answers = dict(zip(texts,workers.map(cache.choose,texts)))
                matched = sum(counts.get(answers[text],0) for text,counts in validation.items())
                total = sum(sum(counts.values()) for counts in validation.values())
                result[name] = dict(matched=matched,total=total,accuracy=matched/total,
                                    distinct_keys=len({answers[t] for t in validation}))
                print(name,result[name],flush=True)
        save(folder/"hosted-validation.json",result)
    finally:
        for cache in caches.values():
            cache.db.close()


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
