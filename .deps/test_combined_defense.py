"""Compare combining central defensive coaching and long-free-kick positioning against both parents."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from match_store import load_match,save
from match_analysis import score_totals
from passing_reward import passing_stats
from test_restart_flight import SOURCE,ROOT,CACHE,fixtures,config as flight_config,qualification,twenty_clean_wins
from test_displayed_choices import OUT as COACH
from player_context import messages_at
from sampling_protocol import displayed_keys
from phase_controls import keys_for,options

OUT=SOURCE.parents[2]/"combined-defense"

def make(which):
    if which=="usual":return flight_config("usual")
    if which=="meet":return flight_config("meet")
    f=json.loads((COACH/"matches/fable/features.json").read_text())
    if which!="fable":
        m=which.removeprefix("fable-")
        f["restart_flight"]=flight_config(m)["restart_flight"]
    return f

def measure(stage,which,seeds):
    fs=make(which);scores=[];passes=Counter();switches=0;choices=Counter()
    systems={fs[k]["system"]:k for k in ("central_break","restart_flight") if k in fs}
    legal=keys_for(*options(fs))
    for g in fixtures(OUT/stage/which,fs,seeds):
        scores.append(g["score"]);passes.update(passing_stats(g))
        for i,r in enumerate(g["decisions"]):
            switches+=r["reply"]=="w"
            if systems:
                system,text=messages_at(g,i)
                s=system["content"]
                if s in systems:
                    assert r["reply"] in displayed_keys(text["content"],legal)
                    choices[systems[s]]+=1
    return dict(**score_totals(scores),scores=scores,passing=passes,choices=choices,switches=switches)

def improvement(a,b):
    return (a["goals_against"]<=b["goals_against"] and a["clean_wins"]>=b["clean_wins"] and
           (a["goals_against"]<b["goals_against"] or a["clean_wins"]>b["clean_wins"]) and
           a["wins"]>=b["wins"]-1 and a["goals_for"]>=.85*b["goals_for"])

def main():
    stages={"development":list(range(10421,10453)),"confirmation":list(range(10453,10517))}
    OUT.mkdir(exist_ok=True)
    save(OUT/"design.json",dict(seeds=stages,rule="Evaluate ordinary play, the two confirmed single contexts and both combinations. The combined context must keep or increase clean wins and keep or decrease conceded goals against all three controls. Require strict improvement in at least one of those two measures over every control, at most one lost win and at least 85% of each control's goals scored. After screening, repeat on 64 new medium matches, then enter the standard frozen 20-match gate."))
    controls=("usual","meet","fable");modes=(*controls,"fable-meet","fable-screen")
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            jobs={k:pool.submit(measure,stage,k,seeds) for k in modes}
            results={k:j.result() for k,j in jobs.items()}
        save(OUT/f"{stage}.json",results)
        print(stage,{k:[a[n] for n in ("wins","clean_wins","goals_for","goals_against")] for k,a in results.items()},flush=True)
        allowed=[k for k in modes if k not in controls and all(improvement(results[k],results[c]) for c in controls)]
        if not allowed:save(OUT/"decision.json",dict(stopped=stage));return
        picked=max(allowed,key=lambda k:(results[k]["clean_wins"],-results[k]["goals_against"],results[k]["goals_for"]));modes=(*controls,picked)
    d=OUT/"confirmation"/picked
    subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*[str(d/f"match-{s}.json") for s in seeds[::21]],"--cache",str(CACHE)],cwd=ROOT,check=True)
    m,r=qualification(d,"medium")
    if r["passed"] and twenty_clean_wins(r["scores"]):qualification(m,"hard")

if __name__=="__main__":main()
