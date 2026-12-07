"""Compare the passing checkpoint's recovery with and without a native defensive switch."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from central_break import GUIDE, briefing
from defensive_switch import SWITCH_RULES
from evaluate_inkling import SCENARIO
from match_analysis import score_totals
from match_store import load_match, save
from passing_reward import passing_stats
from player_context import system_prompt
from qualify_defensive_trials import CACHE, qualification, twenty_clean_wins

RISK = ROOT/"runs/tinker-imitation/concession-risk"
SOURCE = RISK/"pass-length/adapter/available-actions"
OUT = RISK/"central-break"
STAGES = {"development": list(range(10001,10021)), "confirmation": list(range(10021,10061))}
MODES = ("usual","recovery","switch")


def configuration(mode):
    features = json.loads((SOURCE/"features.json").read_text())
    if mode != "usual":
        switch = mode == "switch"
        prompt = system_prompt(12,SCENARIO,1,GUIDE)
        if switch:
            prompt += "\n"+SWITCH_RULES
            features["defensive_switch"] = {}
        features["central_break"] = dict(system=prompt,switch=switch)
    return features


def matches(stage,mode,seeds):
    folder = OUT/stage/mode
    folder.mkdir(parents=True,exist_ok=True)
    features = configuration(mode)
    save(folder/"features.json",features)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        shutil.copyfile(SOURCE/name,folder/name)
    subprocess.run([str(ROOT/".training/bin/python"),"evaluate_inkling.py",str(folder),"--view","12",
                    "--interval","1","--difficulty","medium","--checkpoint",str(folder/"sampler-checkpoint.txt"),
                    "--cache",str(CACHE),"--seeds",*map(str,seeds)],cwd=ROOT,check=True)
    counts, passes, scores = Counter(),Counter(),[]
    for seed in seeds:
        g=load_match(folder/f"match-{seed}.json")
        assert g["finished"] and g["frames"]==len(g["decisions"])==3001
        scores.append(g["score"])
        passes.update(passing_stats(g))
        if mode=="usual":
            continue
        for i,r in enumerate(g["decisions"]):
            cue=briefing(g,i)
            if cue is None:
                continue
            keys=cue[1]
            counts["special_decisions"]+=1
            counts["outside_menu"]+=r["reply"] not in keys
            counts["switch_offered"]+="w" in keys
            counts["chose_first"]+=r["reply"]==keys[0]
            if r["reply"]=="w":
                counts["taps"]+=1
                after=g["decisions"][i+1]["state"] if i<3000 else g["final_state"]
                counts["shirt_changed"]+=after["active"]!=r["state"]["active"]
            if "switch changed your shirt" in cue[0]:
                counts["after_switch_decisions"]+=1
    return dict(**score_totals(scores),scores=scores,context=counts,passing=passes)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/"design.json",dict(stages=STAGES, variants=MODES,
         rule="Screen three contexts on 20 paired full medium games. Take the variant with the most clean wins, then fewest concessions, then most goals. Require more clean wins or fewer goals conceded without losing clean wins, at most one fewer win, and at least 85% of the prior goals for. Repeat on 40 new seeds before fresh medium qualification. Count actual switches, changed shirts, subsequent choices and out-of-menu replies."))
    modes=MODES
    for stage,seeds in STAGES.items():
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            jobs={m:pool.submit(matches,stage,m,seeds) for m in modes}
            result={m:job.result() for m,job in jobs.items()}
        save(OUT/f"{stage}.json",result)
        print(stage,{m:(r["wins"],r["clean_wins"],r["goals_for"],r["goals_against"],r["context"]) for m,r in result.items()},flush=True)
        old=result["usual"]
        eligible=[m for m in modes if m!="usual" and not result[m]["context"].get("outside_menu")
                  and result[m]["clean_wins"]>=old["clean_wins"] and result[m]["goals_against"]<=old["goals_against"]
                  and (result[m]["clean_wins"]>old["clean_wins"] or result[m]["goals_against"]<old["goals_against"])
                  and result[m]["wins"]>=old["wins"]-1 and result[m]["goals_for"]>=.85*old["goals_for"]]
        if not eligible:
            save(OUT/"decision.json",dict(stopped=stage))
            return
        best=max(eligible,key=lambda m:(result[m]["clean_wins"],-result[m]["goals_against"],result[m]["goals_for"]))
        modes=("usual",best)
    folder=OUT/"confirmation"/best
    subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",
                    *[str(folder/f"match-{s}.json") for s in seeds[::15]],"--cache",str(CACHE)],cwd=ROOT,check=True)
    medium,res=qualification(folder,"medium")
    if res["passed"] and twenty_clean_wins(res["scores"]):
        qualification(medium,"hard")


if __name__=="__main__":
    main()
