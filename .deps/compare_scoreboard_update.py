"""Play the supervised starting checkpoint and the outcome-updated checkpoint on identical unseen medium games."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_analysis import score_totals
from match_store import load_match,save

SOURCE=ROOT/"runs/tinker-imitation/goal-tuned-pair-distillation"
OUT=SOURCE/"scoreboard-comparison"
SEEDS=list(range(5101,5121))


def evaluate(name):
    base=SOURCE/name
    folder=OUT/name
    folder.mkdir(exist_ok=True)
    until=time.monotonic()+3*3600
    checkpoint=base/"sampler-checkpoint.txt"
    while not checkpoint.is_file():
        if time.monotonic()>=until:
            raise TimeoutError(f"Starting weights not ready in {base}")
        time.sleep(5)
    for file in ("tactics.txt","features.json"):
        if (base/file).read_bytes()!=(SOURCE/file).read_bytes():
            raise ValueError(f"Observation format mismatch in {base/file}")
        shutil.copyfile(base/file,folder/file)
    cmd=[str(ROOT/".training/bin/python"),"-u",str(ROOT/"evaluate_inkling.py"),str(folder),
         "--checkpoint",str(checkpoint),"--interval","1","--view","12","--difficulty","medium",
         "--cache",str(ROOT/"runs/reliability/v03/hosted-actions.sqlite"),"--seeds",*map(str,SEEDS)]
    subprocess.run(cmd,check=True)
    scores=[]
    for s in SEEDS:
        g=load_match(folder/f"match-{s}.json")
        assert g["seed"]==s and g["finished"] and g["frames"]==3001
        scores.append(g["score"])
    return dict(**score_totals(scores),scores=scores)


if __name__=="__main__":
    design=json.loads((SOURCE/"on-policy-outcomes/design.json").read_text())
    assert set(SEEDS).isdisjoint(design["training"]+design["validation"])
    OUT.mkdir(exist_ok=True)
    names=("resumable","scoreboard-update")
    save(OUT/"design.json",dict(seeds=SEEDS,difficulty="medium",checkpoints=names,
         comparison="Identical field descriptions and full-match seeds. Only the paired goal-outcome update differs."))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=dict(zip(names,pool.map(evaluate,names)))
    save(OUT/"results.json",dict(seeds=SEEDS,policies=results))
    print(results,flush=True)
