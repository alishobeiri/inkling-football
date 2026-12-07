"""Compare a low-risk passing outlet in the specific game state of a clean two-goal lead."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import subprocess

from test_clearance_heading import CACHE,CONTROLS,DEV,ROOT,SCENARIO,SOURCE
from lead_outlet import GUIDE,messages
from match_analysis import score_totals
from match_store import load_match,save
from passing_reward import passing_stats
from player_context import system_prompt

OUT=SOURCE.parent/"lead-outlet"
CONFIRM=list(range(8361,8401))


def evaluate(stage,mode,seeds):
    folder=OUT/stage/mode
    if stage!="development" or mode!="usual":
        folder.mkdir(exist_ok=True,parents=True);cfg=json.loads((SOURCE/"features.json").read_text())
        if mode=="outlet":
            info=json.loads((ROOT/"runs/tinker-imitation/goal-tuned-pair-distillation/pass-outcomes/full-matches/forecast/features.json").read_text())["pass_outcomes"]
            cfg["lead_outlet"]=dict(path=info["path"],sha256=info["sha256"],system=system_prompt(12,SCENARIO,1,GUIDE))
        save(folder/"features.json",cfg)
        for f in ("tactics.txt","sampler-checkpoint.txt"):shutil.copyfile(SOURCE/f,folder/f)
        subprocess.run([str(ROOT/".training/bin/python"),"-u","evaluate_inkling.py",str(folder),"--view","12","--interval","1",
                        "--difficulty","medium","--cache",str(CACHE),"--checkpoint",str(folder/"sampler-checkpoint.txt"),
                        "--seeds",*map(str,seeds)],check=True,cwd=ROOT)
    scores=[];count=Counter()
    for seed in seeds:
        d=(CONTROLS[0] if seed<7600 else CONTROLS[1]) if stage=="development" and mode=="usual" else folder
        g=load_match(d/f"match-{seed}.json");assert g["seed"]==seed and g["finished"] and g["frames"]==len(g["decisions"])==3001
        scores.append(g["score"]);count["completed_passes"]+=passing_stats(g)["completed"]
        for i,r in enumerate(g["decisions"]):
            s=r["state"];after=g["decisions"][i+1]["state"] if i+1<len(g["decisions"]) else g["final_state"]
            if s["score"][0]>=2 and s["score"][1]==0:
                count["ticks_protecting_clean_lead"]+=1;count["lost_clean_lead"]+=after["score"][1]>0
                if mode=="outlet":
                    m=messages(g,i)
                    if m:
                        if "completion chance" in m[1]["content"]:
                            count["offered_short"]+=1;count["chose_short"]+=r["reply"]=="p"
                        else:count["aimed_next_tick"]+=r["reply"]==m[1]["content"].split(". ")[1][0]
    return dict(**score_totals(scores),scores=scores,passing=count)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    save(OUT/"design.json",dict(development=DEV,confirmation=CONFIRM,
         hypothesis="On a clean lead of at least two, replace speculative kicks outside shooting range with an optional short outlet when predicted completion is at least 65%, risk of a deep turnover is at most 10%, and the predicted advantage over an available long option is at least ten percentage points. Use the established policy otherwise. Compare goals, clean wins and completed passes on the same full games."))
    for stage,seeds in (("development",DEV),("confirmation",CONFIRM)):
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs={m:pool.submit(evaluate,stage,m,seeds) for m in ("usual","outlet")}
            r={m:f.result() for m,f in jobs.items()}
        save(OUT/f"{stage}.json",r);old,new=r["usual"],r["outlet"]
        print(stage,{m:(v["wins"],v["clean_wins"],v["goals_for"],v["goals_against"],v["passing"]) for m,v in r.items()},flush=True)
        if new["clean_wins"]<=old["clean_wins"] or new["wins"]<old["wins"] or new["goals_against"]>old["goals_against"]:break
