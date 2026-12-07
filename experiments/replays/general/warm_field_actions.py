"""Sample the most frequent exact field descriptions with the specified hosted Inkling checkpoint."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate_inkling import DecisionCache


def warm(folder,source,limit,base):
    examples=json.loads(source.read_text())
    system=examples[0][0]["content"]
    assert all(row[0]["content"]==system for row in examples)
    counts=Counter(row[-2]["content"] for row in examples)
    checkpoint=None if base else (folder/"sampler-checkpoint.txt").read_text().strip()
    cache=DecisionCache(ROOT/"runs/reliability/v03/hosted-actions.sqlite",system,checkpoint)
    prompts=[p for p,_ in counts.most_common(limit)]
    try:
        with ThreadPoolExecutor(max_workers=16) as workers:
            replies=Counter(workers.map(cache.choose,prompts))
        print("Checked",len(prompts),"distinct field descriptions",dict(replies),flush=True)
    finally:
        cache.db.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path);p.add_argument("--examples",type=Path)
    p.add_argument("--limit",type=int,default=1500);p.add_argument("--base",action="store_true")
    p.add_argument("--wait",action="store_true",help="Start sampling once the checkpoint in this directory exists")
    a=p.parse_args()
    if a.wait and not a.base:
        deadline=time.monotonic()+3600
        while not (a.folder/"sampler-checkpoint.txt").is_file():
            if time.monotonic()>=deadline:
                raise TimeoutError(f"Checkpoint not ready in {a.folder}")
            time.sleep(3)
    warm(a.folder,a.examples or a.folder/"examples.json",a.limit,a.base)
