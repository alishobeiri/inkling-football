"""Take a held-out defensive action ranking into independently seeded full matches."""
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from danger_outcome_context import GUIDE,messages
from defensive_switch import SWITCH_RULES
from evaluate_inkling import SCENARIO
from match_analysis import score_totals
from match_store import load_match,save
from player_context import system_prompt

SOURCE=ROOT/"runs/tinker-imitation/concession-risk/frozen"
OUT=SOURCE.parent/"danger-interventions"
CACHE=ROOT/"runs/reliability/v03/hosted-actions.sqlite"
SEEDS=list(range(8281,8321))


def play(mode):
    folder=OUT/"full-matches"/mode;folder.mkdir(exist_ok=True,parents=True)
    fs=json.loads((SOURCE/"features.json").read_text())
    if mode=="outcome":
        cfg=json.loads((OUT/"model.json").read_text())
        cfg["system"]=system_prompt(12,SCENARIO,1,GUIDE)+"\n"+SWITCH_RULES
        fs.update(defensive_switch={},danger_outcomes=cfg)
    save(folder/"features.json",fs)
    for f in ("sampler-checkpoint.txt","tactics.txt"):shutil.copyfile(SOURCE/f,folder/f)
    subprocess.run([str(ROOT/".training/bin/python"),"-u","evaluate_inkling.py",str(folder),
                    "--view","12","--interval","1","--difficulty","medium","--seeds",*map(str,SEEDS),
                    "--cache",str(CACHE),"--checkpoint",str(folder/"sampler-checkpoint.txt")],check=True,cwd=ROOT)
    scores=[];recommendations=followed=0
    for s in SEEDS:
        g=load_match(folder/f"match-{s}.json")
        assert g["seed"]==s and g["finished"] and g["frames"]==len(g["decisions"])==3001
        scores.append(g["score"])
        if mode=="outcome":
            for i,r in enumerate(g["decisions"]):
                m=messages(g,i)
                if m and m[0]["content"]==cfg["system"]:
                    recommendations+=1;followed+=r["reply"]==m[1]["content"].split("replays favor ")[1][0]
    return dict(**score_totals(scores),scores=scores,recommendations=recommendations,followed=followed)


if __name__=="__main__":
    save(OUT/"match-design.json",dict(seeds=SEEDS,condition="Positive conceded-goal reduction in both tuning and reserved counterfactual positions, with at most one lost goal scored and at least eight changed decisions in each. Run full medium fixtures on independent seeds."))
    while not (OUT/"held-out.json").is_file():time.sleep(3)
    if not json.loads((OUT/"held-out.json").read_text())["advance_to_full_matches"]:
        print("Held-out action choices did not pass the promotion criterion.",flush=True);sys.exit()
    with ThreadPoolExecutor(max_workers=2) as pool:
        result=dict(zip(("usual","outcome"),pool.map(play,("usual","outcome")),strict=True))
    save(OUT/"full-results.json",result)
    print({k:(v["wins"],v["clean_wins"],v["goals_for"],v["goals_against"]) for k,v in result.items()},flush=True)
