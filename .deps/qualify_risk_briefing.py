"""Cross-check a confirmed defensive briefing against saved hosted decisions before fresh qualification."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_store import load_match
from qualify_inkling import LADDER,start,run

OUT=ROOT/"runs/tinker-imitation/concession-risk";FROZEN=OUT/"frozen"
CACHE=ROOT/"runs/reliability/v03/hosted-actions.sqlite"

if __name__=="__main__":
    deadline=time.monotonic()+2*3600
    while not (OUT/"confirmation.json").exists():
        if time.monotonic()>deadline:raise TimeoutError("Risk briefing confirmation unfinished")
        time.sleep(3)
    result=json.loads((OUT/"confirmation.json").read_text())
    best=next(k for k in result if k!="original")
    def quality(t):return t["clean_wins"],-t["goals_against"],t["wins"],t["goals_for"]
    if quality(result[best])<=quality(result["original"]):
        print("Confirmation did not improve clean-win results.",result,flush=True)
        sys.exit()
    while not (FROZEN/"sampler-checkpoint.txt").is_file():
        if time.monotonic()>deadline:raise TimeoutError("Risk briefing was not frozen")
        time.sleep(1)
    seeds=json.loads((OUT/"match-design.json").read_text())["confirmation"][::9]
    subprocess.run([str(ROOT/".training/bin/python"),"-u","evaluate_inkling.py",str(FROZEN),
            "--checkpoint",str(FROZEN/"sampler-checkpoint.txt"),"--view","12","--interval","1",
            "--cache",str(CACHE),"--difficulty","medium","--seeds",*map(str,seeds)],cwd=ROOT,check=True)
    paths=[]
    for s in seeds:
        p=FROZEN/f"match-{s}.json";g=load_match(p)
        assert g["seed"]==s and g["frames"]==3001 and g["finished"]
        assert g["score"]==json.loads((OUT/best/f"seed-{s}.json").read_text())["score"]
        paths.append(p)
    subprocess.run([str(ROOT/".football/bin/python"),"-u","verify_evaluation.py",*map(str,paths),"--cache",str(CACHE)],cwd=ROOT,check=True)
    existing=[p.parent for p in (LADDER/"medium").glob("*/frozen.json")
              if json.loads(p.read_text())["source"]==str(FROZEN)]
    folder=max(existing) if existing else start(FROZEN,"medium")
    if not (folder/"result.json").exists():
        run(folder,CACHE)
    print("Fresh risk briefing qualification",folder,flush=True)
