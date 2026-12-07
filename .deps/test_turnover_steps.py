"""Compare the turnover instruction on fresh pairs of complete single-player matches."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audit_turnover_steps import events,totals,OUT
from evaluate_inkling import SCENARIO
from match_analysis import score_totals
from match_store import load_match,save
from qualify_defensive_trials import CACHE,qualification,twenty_clean_wins
from test_central_break import SOURCE
from player_context import system_prompt
from turnover_steps import GUIDE,briefing

SYSTEM=system_prompt(12,SCENARIO,1,GUIDE)
STAGES={"development":list(range(10061,10081)),"confirmation":list(range(10081,10121))}


def matches(stage,method,seeds,parent=OUT):
    p=parent/stage/method
    p.mkdir(parents=True,exist_ok=True)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        shutil.copyfile(SOURCE/name,p/name)
    settings=json.loads((SOURCE/"features.json").read_text())
    if method!="usual":
        settings["turnover_steps"]=dict(system=SYSTEM)
        if method.startswith("first-"):
            settings["turnover_steps"].update(scope="openings",opening=method.removeprefix("first-"))
        elif method!="turn":
            settings["turnover_steps"]["scope"]=method
    save(p/"features.json",settings)
    subprocess.run([str(ROOT/".training/bin/python"),"evaluate_inkling.py",str(p),"--view","12","--interval","1",
                    "--difficulty","medium","--cache",str(CACHE),"--checkpoint",str(p/"sampler-checkpoint.txt"),
                    "--seeds",*map(str,seeds)],cwd=ROOT,check=True)
    scores=[]; transitions=[]; buttons=Counter()
    for seed in seeds:
        g=load_match(p/f"match-{seed}.json")
        assert len(g["decisions"])==g["frames"]==3001 and g["finished"] and g["seed"]==seed
        scores.append(g["score"])
        transitions.extend(events(g))
        if method!="usual":
            for i,row in enumerate(g["decisions"]):
                cue=briefing(g,i)
                if cue:
                    buttons["choices"]+=1
                    buttons["before_opponent_touch"]+=row["state"]["possession"][0]==-1
                    buttons["outside_menu"]+=row["reply"] not in cue[1]
                    base=next(k for k in cue[1] if "moving away from the ball" in cue[0].split(k+"=")[1].split(" | ")[0])
                    buttons["selected_alternative"]+=row["reply"] in cue[1] and row["reply"]!=base
    return dict(**score_totals(scores),scores=scores,steps=totals(transitions),buttons=buttons)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    save(OUT/"design.json",dict(stages=STAGES,baseline=str(SOURCE),
         intervention="During the first half second of the new opponent possession, when our outfielder already moves away and the ranked direction keeps going away from both the ball and the assigned defensive target, present the existing button and a turn toward their next touch or the inside lane. Inkling chooses. Both arms use the same hosted checkpoint.",
         gate="Require a smaller proportion of sustained initial retreats and no additional concessions or lost clean wins on both sets. Permit at most one fewer match win, require at least 85% of normal scoring and all answers in the menu. Then run fresh medium qualification."))
    for stage,seeds in STAGES.items():
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs={k:pool.submit(matches,stage,k,seeds) for k in ("usual","turn")}
            result={k:j.result() for k,j in jobs.items()}
        save(OUT/f"{stage}.json",result)
        a=result["turn"];b=result["usual"]
        print(stage,{k:[v[x] for x in ("wins","clean_wins","goals_for","goals_against","steps","buttons")] for k,v in result.items()},flush=True)
        passed=(a["steps"]["away"]*b["steps"]["eligible"]<b["steps"]["away"]*a["steps"]["eligible"]
                and a["goals_against"]<=b["goals_against"] and a["clean_wins"]>=b["clean_wins"]
                and a["wins"]>=b["wins"]-1 and a["goals_for"]>=.85*b["goals_for"]
                and not a["buttons"].get("outside_menu"))
        if not passed:
            save(OUT/"decision.json",dict(stopped=stage));return
    folder=OUT/"confirmation/turn"
    subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*[str(folder/f"match-{s}.json") for s in seeds[::15]],"--cache",str(CACHE)],cwd=ROOT,check=True)
    medium,m=qualification(folder,"medium")
    if m["passed"] and twenty_clean_wins(m["scores"]):
        qualification(medium,"hard")


if __name__=="__main__":
    main()
