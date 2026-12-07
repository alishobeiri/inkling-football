"""Compare two ways of defending the predicted drop of an opponent's long free kick."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluate_inkling import SCENARIO
from fit_restart_flight import OUT
from match_analysis import score_totals
from match_store import load_match,save
from passing_reward import passing_stats
from player_context import system_prompt
from qualify_defensive_trials import CACHE,qualification,twenty_clean_wins
from restart_flight import GUIDE,briefing,opposing
from sampling_protocol import MENU_SUFFIX
from test_central_break import SOURCE

SYSTEM=system_prompt(12,SCENARIO,1,GUIDE)+MENU_SUFFIX

def config(mode):
    f=json.loads((SOURCE/"features.json").read_text())
    if mode!="usual":
        v=json.loads((OUT/"validation.json").read_text())
        f["restart_flight"]=dict(system=SYSTEM,approach=mode,path=v["path"],sha256=v["sha256"])
    return f

def fixtures(d,features,seeds):
    d.mkdir(exist_ok=True,parents=True)
    for n in ("tactics.txt","sampler-checkpoint.txt"):shutil.copyfile(SOURCE/n,d/n)
    save(d/"features.json",features)
    subprocess.run([str(ROOT/".training/bin/python"),"evaluate_inkling.py",str(d),"--view","12","--interval","1","--difficulty","medium",
                    "--cache",str(CACHE),"--checkpoint",str(d/"sampler-checkpoint.txt"),"--seeds",*map(str,seeds)],check=True,cwd=ROOT)
    for s in seeds:
        g=load_match(d/f"match-{s}.json");rows=g["decisions"];assert g["finished"] and g["frames"]==len(rows)==3001
        yield g

def evaluate(stage,mode,seeds):
    scores=[];counts=Counter();passes=Counter()
    for g in fixtures(OUT/stage/mode,config(mode),seeds):
        rows=g["decisions"]
        scores.append(g["score"]);passes.update(passing_stats(g));inflight=False
        for i,r in enumerate(rows):
            st=r["state"]
            if i and opposing(rows[i-1]["state"]) and st["mode"]=="normal":
                inflight=True;counts["opposing_restarts"]+=1
            if inflight:
                if i and st["score"][1]>rows[i-1]["state"]["score"][1]:
                    counts["conceded_before_regain_or_restart"]+=1
                if st["mode"]!="normal" or st["possession"][0]==0 or i and st["score"]!=rows[i-1]["state"]["score"]:inflight=False
            if mode!="usual" and (cue:=briefing(g,i)):
                counts["menu_choices"]+=1;counts["outside_menu"]+=r["reply"] not in cue[1]
                counts["chose_new_option"]+=r["reply"]==cue[1][1]
    return dict(**score_totals(scores),scores=scores,free_kicks=counts,passing=passes)

def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");stages={"development":list(range(10301,10321)),"confirmation":list(range(10321,10361))}
    save(OUT/"design.json",dict(groups=stages,rule="Compare the unchanged passing player with meeting the drop or screening 1.7 m goal-side. Use only the observed restart and ball flight. Advance to independent confirmation if goals against and clean wins are at least as good with an improvement in either, allowing at most one fewer win and keeping at least 85% of goals for. The same rule applies before fresh qualification."))
    modes=("usual","meet","screen")
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            jobs={m:pool.submit(evaluate,stage,m,seeds) for m in modes};result={m:j.result() for m,j in jobs.items()}
        save(OUT/f"{stage}.json",result);print(stage,{k:[v[n] for n in ("wins","clean_wins","goals_for","goals_against","free_kicks")] for k,v in result.items()},flush=True)
        b=result["usual"]
        eligible=[k for k,a in result.items() if k!="usual" and not a["free_kicks"]["outside_menu"] and a["clean_wins"]>=b["clean_wins"] and a["goals_against"]<=b["goals_against"] and (a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"]) and a["wins"]>=b["wins"]-1 and a["goals_for"]>=.85*b["goals_for"]]
        if not eligible:
            save(OUT/"decision.json",dict(stopped=stage));return
        selected=max(eligible,key=lambda k:(result[k]["clean_wins"],-result[k]["goals_against"],result[k]["goals_for"]));modes=("usual",selected)
    d=OUT/"confirmation"/selected
    subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*[str(d/f"match-{s}.json") for s in seeds[::15]],"--cache",str(CACHE)],cwd=ROOT,check=True)
    m,r=qualification(d,"medium")
    if r["passed"] and twenty_clean_wins(r["scores"]):qualification(m,"hard")

if __name__=="__main__":main()
