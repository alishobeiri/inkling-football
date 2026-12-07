"""Measure marking a receiver and preparing a first touch separately and together at full time."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_store import load_match,save
from match_analysis import score_totals
from passing_reward import passing_stats

RUN=ROOT/"runs/tinker-imitation"
MARK=RUN/"opponent-pass-forecast"
FIRST=RUN/"goal-tuned-pair-distillation/ground-reception-coaching"
OUT=FIRST.parent/"marking-and-first-touch"
SOURCES={"original":MARK/"baseline","mark":MARK/"nearest","receive":FIRST/"coached"}
COHORTS={"marking":list(range(5541,5561)),"first-touch":list(range(5941,5961))}


def play(job):
    variant,block=job
    seeds=COHORTS[block]
    folder=OUT/variant
    old={(True,"original"):MARK/"baseline",(True,"mark"):MARK/"nearest",
         (False,"original"):FIRST/"baseline",(False,"receive"):FIRST/"coached"}
    existing=old.get((block=="marking",variant))
    if existing:
        folder=existing
    else:
        missing=[s for s in seeds if not (folder/f"match-{s}.json").is_file()]
        if missing:
            subprocess.run([str(ROOT/".training/bin/python"),"-u","evaluate_inkling.py",str(folder),
                "--checkpoint",str(folder/"sampler-checkpoint.txt"),"--view","12","--interval","1",
                "--cache","runs/reliability/v03/hosted-actions.sqlite","--difficulty","medium",
                "--seeds",*map(str,missing)],check=True,cwd=ROOT)
    assert (folder/"tactics.txt").read_bytes()==(SOURCES["original"]/"tactics.txt").read_bytes()
    md=json.loads((folder/"settings.json").read_text())
    assert md["sampler_checkpoint"]==(SOURCES["mark"]/"sampler-checkpoint.txt").read_text().strip()
    games=[load_match(folder/f"match-{s}.json") for s in seeds]
    assert all(g["finished"] and g["seed"]==s and g["frames"]==3001 for s,g in zip(seeds,games))
    scores=[g["score"] for g in games]
    return dict(scores=scores,**score_totals(scores),completed_passes=sum(passing_stats(g)["completed"] for g in games))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    cfg={k:json.loads((p/"features.json").read_text()) for k,p in SOURCES.items()}
    assert cfg["mark"]["demonstration_scout"]==cfg["receive"]["demonstration_scout"]==cfg["original"]["demonstration_scout"]
    cfg["both"]=cfg["mark"]|cfg["receive"]
    for name,conf in cfg.items():
        f=OUT/name;f.mkdir(exist_ok=True)
        save(f/"features.json",conf)
        for n in ("sampler-checkpoint.txt","tactics.txt"):
            shutil.copyfile(SOURCES["mark"]/n,f/n)
    save(OUT/"design.json",dict(cohorts=COHORTS,policies=list(cfg),difficulty="medium",
         comparison="The two cues activate on different possessions. Cross both previous development cohorts and retain the existing matched controls."))
    # Each evaluation directory has a single writer, including its shared settings and cache.
    def blocks(name):
        return {block:play((name,block)) for block in COHORTS}
    with ThreadPoolExecutor(max_workers=3) as pool:
        all_results=dict(zip(cfg,pool.map(blocks,cfg)))
    results={}
    for name,parts in all_results.items():
        combined=[s for part in parts.values() for s in part["scores"]]
        results[name]=dict(**score_totals(combined),completed_passes=sum(p["completed_passes"] for p in parts.values()),cohorts=parts)
    save(OUT/"results.json",results)
    print({k:{f:v for f,v in row.items() if f!="cohorts"} for k,row in results.items()},flush=True)
