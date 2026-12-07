"""Finish interrupted evaluation cohorts from their frozen settings and completed match traces."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_store import load_match


def run(task):
    folder,seeds=task;settings=json.loads((folder/"settings.json").read_text())
    assert settings["scenario"]=="11_vs_11_stochastic" and settings["view"]==12 and settings["interval"]==1
    cmd=[str(ROOT/".training/bin/python"),"-u","evaluate_inkling.py",str(folder),"--view","12","--interval","1",
         "--difficulty","medium","--cache","runs/reliability/v03/hosted-actions.sqlite"]
    if settings.get("sampler_checkpoint"):
        cp=next(q/"sampler-checkpoint.txt" for q in (folder,folder.parent) if
                (q/"sampler-checkpoint.txt").is_file() and (q/"sampler-checkpoint.txt").read_text().strip()==settings["sampler_checkpoint"])
        cmd+=["--checkpoint",str(cp)]
    for attempt in range(3):
        missing=[s for s in seeds if not (folder/f"match-{s}.json").is_file()]
        if not missing:break
        print(folder,"remaining",len(missing),flush=True)
        run=subprocess.run(cmd+["--seeds",*map(str,missing)],cwd=ROOT)
        if run.returncode and attempt<2:time.sleep(10)
    for s in seeds:
        match=load_match(folder/f"match-{s}.json")
        assert match["finished"] and match["frames"]==3001 and match["seed"]==s
    print("Completed",folder,len(seeds),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("folders",type=Path,nargs="+")
    a=p.parse_args()
    tasks=[]
    for folder in a.folders:
        if folder.parent.name=="match-field-first-choice":
            seeds=list(range(3411,3419))
        else:
            design=json.loads((folder.parent/"match-design.json").read_text())
            assert folder.name in design["policies"]
            seeds=design["seeds"]
        tasks.append((folder,seeds))
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(run,t) for t in tasks]
        for f in as_completed(futures):f.result()
