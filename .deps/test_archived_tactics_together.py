"""Compare two previously qualified instructions and their combination on the current passing player."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json

from audit_new_qualifications import audit
from branch_runner_or_carrier import ROOT
from match_analysis import score_totals
from match_store import save
from own_half_possessions import own_half_outcomes
from player_context import messages_at
from test_central_regain import BASE
from test_restart_flight import fixtures,qualification,twenty_clean_wins

OUT=ROOT/"runs/tinker-imitation/concession-risk/paired-qualified-tactics"
ARCHIVE=ROOT/"runs/staged-reliability/medium"
SOURCES={"central_break":ARCHIVE/"20261202T100026061710Z","onside_passing":ARCHIVE/"20261202T102127485180Z"}
ARMS={"regular":(),"break":("central_break",),"offside":("onside_passing",),"both":tuple(SOURCES)}


def play(stage,mode,seeds):
    fs=json.loads((BASE/"features.json").read_text())
    extras={}
    for key in ARMS[mode]:
        src=SOURCES[key]
        assert (src/"sampler-checkpoint.txt").read_bytes()==(BASE/"sampler-checkpoint.txt").read_bytes()
        older=json.loads((src/"features.json").read_text())
        assert key not in fs and all(v==fs[k] for k,v in older.items() if k in fs)
        extras[key]=older[key]
    fs.update(extras)
    scores=[]
    territory,observed=Counter(),Counter()
    for g in fixtures(OUT/stage/mode,fs,seeds):
        scores.append(g["score"])
        territory.update(own_half_outcomes(g))
        if not extras:
            continue
        for i,r in enumerate(g["decisions"]):
            system=messages_at(g,i)[0]["content"]
            for k,v in extras.items():
                if system==v["system"]:
                    observed[k]+=1
    return dict(**score_totals(scores),territory=territory,shown=observed)


def acceptable(a,b):
    return (a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"] and
            a["goals_against"]<=b["goals_against"] and a["goals_for"]>=.9*b["goals_for"] and
            (a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"]))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    stages=dict(development=list(range(13811,13835)),confirmation=list(range(13835,13875)))
    save(OUT/"design.json",dict(method="In earlier fresh 20-match samples the central-break coach reduced "
         "concessions by five against its contemporary control, and avoiding an offside pass by three against "
         "its contemporary control. Those samples used different seeds. Bring both frozen instructions into "
         "the current possession player's context. Compare all four combinations on one unused set of seeds "
         "and measure that each instruction was actually shown. Select the qualifying player with the most "
         "clean wins, then fewest conceded, most wins and most goals scored. Repeat on forty unused seeds "
         "before fresh medium qualification. A candidate needs no fewer wins or clean wins, no extra "
         "concessions, at least 90% of the baseline goals scored, and strict improvement in a defensive measure.",
         sources={k:str(p) for k,p in SOURCES.items()},seeds=stages))
    modes=list(ARMS)
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs={m:pool.submit(play,stage,m,seeds) for m in modes}
            results={m:j.result() for m,j in jobs.items()}
        choices=[m for m in modes if m!="regular" and all(results[m]["shown"][k]>0 for k in ARMS[m])
                 and acceptable(results[m],results["regular"])]
        selected=max(choices,key=lambda m:(results[m]["clean_wins"],-results[m]["goals_against"],
                     results[m]["wins"],results[m]["goals_for"])) if choices else None
        save(OUT/(stage+".json"),dict(results=results,selected=selected))
        print(stage,results,selected,flush=True)
        if not selected:
            save(OUT/"decision.json",dict(stopped=stage))
            break
        modes=["regular",selected]
    else:
        folder,result=qualification(OUT/"confirmation"/selected,"medium")
        audit(folder,BASE,"paired-original-receiver")
        save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
        if result["passed"] and twenty_clean_wins(result["scores"]):
            qualification(folder,"hard")
