"""Freeze a match-derived coaching prompt for contested balls before the defender's first touch."""
from pathlib import Path
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from dotenv import load_dotenv
from football_loop import coach
from match_store import load_match,save
from player_context import system_prompt

RUN=ROOT/"runs/tinker-imitation"
BASE=RUN/"scout-corrected-goal-search"
PAIR=RUN/"goal-tuned-pair-distillation"
OUT=PAIR/"ground-reception-coaching"

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    load_dotenv(ROOT/".env")
    seeds=[45,54,59,43]
    games=[load_match(BASE/f"match-{s}.json") for s in seeds]
    question=("Write a single short instruction for a defender approaching a contested low loose ball in our defensive third. "
              "All 13 goals conceded across 48 completed development games were preceded within ten seconds by this situation, but more than 330 independent opportunities occurred. "
              "The native engine can buffer a kick before possession when the player can meet the ball; it can accept directional input on the next decision. "
              "The screen shows whether @ or an opponent is closer, the distance to contact, and if a reachable open short outlet exists. The options may include "
              "a short pass (p), a long ground pass (l), a first-time clearance with shot (s), or continuing the approach. After a kick the screen may offer its aiming direction. "
              "Give the player a distinction between a safe passing opportunity, an emergency clearance, and an unreachable ball. "
              "No claim that the early kick is proven to save goals. There may be no reachable short outlet. Return only the instruction for this phase, up to 55 words.")
    save(OUT/"evidence.json",dict(seeds=seeds,request=question))
    advice=OUT/"coach-advice.txt"
    if not advice.is_file():
        advice.write_text(coach(games,OUT,question).strip()+"\n")
    for mode in ("baseline","coached"):
        folder=OUT/mode;folder.mkdir(exist_ok=True)
        cfg=json.loads((BASE/"features.json").read_text())
        if mode=="coached":
            cfg["ground_reception"]=dict(system=system_prompt(12,"11_vs_11_stochastic",1,advice.read_text().strip()))
        save(folder/"features.json",cfg);shutil.copyfile(BASE/"tactics.txt",folder/"tactics.txt")
        shutil.copyfile(PAIR/"sampler-checkpoint.txt",folder/"sampler-checkpoint.txt")
    print(advice.read_text(),flush=True)
