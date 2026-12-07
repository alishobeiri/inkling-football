"""Test whether keeping the ball or passing to a different runner prevents dangerous opponent restarts."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess

from audit_offside_passes import OUT,sample
from match_analysis import score_totals
from match_store import save
from onside_passing import GUIDE,briefing
from passing_reward import passing_stats
from player_context import system_prompt
from sampling_protocol import MENU_SUFFIX
from test_restart_flight import fixtures,ROOT,CACHE,SOURCE,SCENARIO,qualification,twenty_clean_wins

SYSTEM=system_prompt(12,SCENARIO,1,GUIDE)+MENU_SUFFIX

def config(mode):
    fs=json.loads((SOURCE/"features.json").read_text())
    if mode!="usual":fs["onside_passing"]=dict(strategy=mode,system=SYSTEM)
    return fs

def measure(stage,mode,seeds):
    folder=OUT/stage/mode
    tally=Counter();passes=Counter();scores=[]
    for g in fixtures(folder,config(mode),seeds):
        scores.append(g["score"]);passes.update(passing_stats(g))
        for c in sample(folder/f"match-{g['seed']}.json"):
            tally["pass_decisions"]+=1
            tally["target_over_1m_beyond"]+=c["margin"]>1
            tally["subsequent_opposing_free_kick"]+=c["outcome"]=="their free kick"
        if mode=="usual":continue
        for i,r in enumerate(g["decisions"]):
            if cue:=briefing(g,i):
                tally["offside_choices"]+=1;tally["outside"]+=r["reply"] not in cue[1]
                if "You turned" in cue[0]:
                    tally["followup"]+=1;tally["short_after_turn"]+=r["reply"]=="p"
    return dict(**score_totals(scores),scores=scores,passes=passes,decisions=tally)

def main():
    stages={"development":list(range(10361,10381)),"confirmation":list(range(10381,10421))}
    OUT.mkdir(exist_ok=True,parents=True)
    save(OUT/"design.json",dict(stages=stages,rule="Compare carrying or finding a different onside receiver only when the existing ranked pass's likely recipient is over 1 m beyond both the ball and the second-last defender. The player chooses every aim and pass. Require fewer subsequent opponent free kicks, no more goals conceded, at least as many clean wins, at most one lost win and at least 85% of goals scored. Also require more clean wins, fewer conceded, or more goals scored. Repeat the rule on 40 fresh opponents."))
    modes=("usual","carry","outlet")
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            jobs={m:pool.submit(measure,stage,m,seeds) for m in modes};r={m:j.result() for m,j in jobs.items()}
        save(OUT/f"{stage}.json",r);print(stage,{m:[s[n] for n in ("wins","clean_wins","goals_for","goals_against","decisions")] for m,s in r.items()},flush=True)
        b=r["usual"]
        candidates=[k for k,a in r.items() if k!="usual" and not a["decisions"].get("outside") and
            a["decisions"]["subsequent_opposing_free_kick"]<b["decisions"]["subsequent_opposing_free_kick"] and
            a["goals_against"]<=b["goals_against"] and a["clean_wins"]>=b["clean_wins"] and a["wins"]>=b["wins"]-1 and
            a["goals_for"]>=.85*b["goals_for"] and (a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"] or a["goals_for"]>b["goals_for"])]
        if not candidates:save(OUT/"decision.json",dict(stopped=stage));return
        best=max(candidates,key=lambda k:(r[k]["clean_wins"],-r[k]["goals_against"],r[k]["goals_for"],r[k]["passes"]["completed"]));modes=("usual",best)
    folder=OUT/"confirmation"/best
    subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*[str(folder/f"match-{s}.json") for s in seeds[::15]],"--cache",str(CACHE)],cwd=ROOT,check=True)
    m,r=qualification(folder,"medium")
    if r["passed"] and twenty_clean_wins(r["scores"]):qualification(m,"hard")

if __name__=="__main__":main()
