"""Compare fixed-order action explanations before and after learning on matched medium games."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluate_inkling import DecisionCache,SCENARIO
from match_store import load_match,save
from match_analysis import score_totals
from player_context import ACTION_KEYS,system_prompt
from passing_reward import passing_stats

OUT=ROOT/"runs/tinker-imitation/action-effects";START=OUT.parent/"goal-tuned-pair-distillation/resumable"
CACHE=ROOT/"runs/reliability/v03/hosted-actions.sqlite"
SEEDS=list(range(6751,6771))


def evaluate(name):
    folder=OUT/"full-matches"/name;folder.mkdir(parents=True,exist_ok=True)
    cp=(START if name=="before" else OUT)/"sampler-checkpoint.txt"
    deadline=time.monotonic()+10800
    while not cp.exists():
        if time.monotonic()>deadline:raise TimeoutError("Action-effects sampler is not ready")
        time.sleep(4)
    for f in ("features.json","tactics.txt"):
        shutil.copyfile(OUT/f,folder/f)
    shutil.copyfile(cp,folder/cp.name)
    s=system_prompt(12,SCENARIO,1,(folder/"tactics.txt").read_text().strip())
    training=json.loads((OUT/"distributions.json").read_text())["train"]
    ranked=sorted(training,key=lambda txt:sum(training[txt].values()),reverse=True)
    def warm():
        cache=DecisionCache(CACHE,s,cp.read_text().strip())
        try:
            with ThreadPoolExecutor(max_workers=12) as pool:
                for k in pool.map(cache.choose,ranked[:1000]):
                    assert k in ACTION_KEYS
        finally:
            cache.db.close()
    def matches():
        missing=[v for v in SEEDS if not (folder/f"match-{v}.json").exists()]
        if missing:
            subprocess.run([str(ROOT/".training/bin/python"),"-u","evaluate_inkling.py",str(folder),"--view","12","--interval","1",
                 "--difficulty","medium","--cache",str(CACHE),"--checkpoint",str(cp),"--seeds",*map(str,missing)],check=True,cwd=ROOT)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(warm),pool.submit(matches)]
        for f in futures:f.result()
    totals=[];passes=0;actions={}
    for seed in SEEDS:
        g=load_match(folder/f"match-{seed}.json");assert g["frames"]==3001 and g["seed"]==seed and g["finished"]
        totals.append(g["score"]);passes+=passing_stats(g)["completed"]
        for row in g["decisions"]:
            k=row["reply"];actions[k]=actions.get(k,0)+1
    return dict(**score_totals(totals),scores=totals,completed_passes=passes,buttons=actions)


if __name__=="__main__":
    folder=OUT/"full-matches";folder.mkdir(exist_ok=True)
    save(folder/"match-design.json",dict(seeds=SEEDS,policies=["before","after"],difficulty="medium",
        comparison="Displays candidate buttons in a fixed order, with effects derived from current geometry; no displayed preference or logits. "
                   "Every button is chosen by hosted Inkling. Compare the same prompts before and after the 4096-example update."))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=dict(zip(("before","after"),pool.map(evaluate,("before","after"))))
    save(folder/"results.json",results)
    print(results,flush=True)
