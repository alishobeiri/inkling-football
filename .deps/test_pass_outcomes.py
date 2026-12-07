"""Freeze the passing forecast and the coaches' instruction and compare full matches on new seeds."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from dotenv import load_dotenv
from football_loop import coach
from match_store import load_match,save
from player_context import system_prompt

RUN=ROOT/"runs/tinker-imitation";BASE=RUN/"scout-corrected-goal-search"
PAIR=RUN/"goal-tuned-pair-distillation"
OUT=PAIR/"pass-outcomes";LIVE=OUT/"full-matches"
SEEDS=list(range(6701,6721))


def run(name):
    folder=LIVE/name
    missing=[s for s in SEEDS if not (folder/f"match-{s}.json").exists()]
    if missing:
        subprocess.run([str(ROOT/".training/bin/python"),"-u","evaluate_inkling.py",str(folder),
            "--checkpoint",str(folder/"sampler-checkpoint.txt"),"--view","12","--interval","1",
            "--difficulty","medium","--cache","runs/reliability/v03/hosted-actions.sqlite",
            "--seeds",*map(str,missing)],check=True,cwd=ROOT)


if __name__=="__main__":
    deadline=time.monotonic()+7200
    while not (OUT/"held-out.json").exists():
        if time.monotonic()>deadline:raise TimeoutError("Passing forecast unfinished")
        time.sleep(3)
    report=json.loads((OUT/"held-out.json").read_text())
    a,b=report["baseline"],report["selected"]
    if b["conceded"]>a["conceded"] or b["next_teammate"]<=a["next_teammate"]:
        print("Held-out passing branches did not improve receipt while maintaining defensive results.",flush=True)
        sys.exit()
    selection=json.loads((OUT/"selection.json").read_text())
    LIVE.mkdir(exist_ok=True)
    load_dotenv(ROOT/".env")
    request=("Write a short football instruction for @, the active ball carrier, under pressure with a forecast for a specific "
        "ground or lofted pass. Give priority to winning without conceding; aim to complete forward passes when possible. "
        "The first decision offers a kick and a customary alternative. If @ takes the kick, the next frame can offer the direction "
        "to release it toward the intended teammate. The numbers estimate a teammate gaining the next possession within four seconds "
        "and an opposing possession deep in our half within six seconds; they are not certainties. An offered receiver can be behind, "
        "square, or forward. Use only these visible facts. This is for active play, not stalling. Return a standalone instruction of up to 50 words.")
    advice=LIVE/"coach-advice.txt"
    if not advice.exists():
        save(LIVE/"coaching-request.json",dict(request=request,training=selection["tune"],reference=selection["tune_baseline"]))
        matches=[load_match(BASE/f"match-{s}.json") for s in (45,54,59)]
        advice.write_text(coach(matches,LIVE,request).strip()+"\n")
    policies=("baseline","forecast")
    save(LIVE/"match-design.json",dict(seeds=SEEDS,policies=policies,difficulty="medium",
         comparison="Same checkpoint and ranked controls. Forecast adds an optional pass and subsequent aiming decision in pressured possessions."))
    for name in policies:
        folder=LIVE/name;folder.mkdir(exist_ok=True)
        cfg=json.loads((BASE/"features.json").read_text())
        if name=="forecast":
            cfg["pass_outcomes"]=dict(**selection["rule"],system=system_prompt(12,"11_vs_11_stochastic",1,advice.read_text().strip()))
        save(folder/"features.json",cfg)
        shutil.copyfile(BASE/"tactics.txt",folder/"tactics.txt")
        shutil.copyfile(PAIR/"sampler-checkpoint.txt",folder/"sampler-checkpoint.txt")
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run,policies))
    subprocess.run([sys.executable,"compare_passing.py",str(LIVE/"baseline"),str(LIVE/"forecast"),
                    "--seeds",*map(str,SEEDS),"--output",str(LIVE/"paired-results.json")],check=True,cwd=ROOT)
