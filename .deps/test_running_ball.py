"""Evaluate the passing-lane and goal-side responses to the forecast next touch."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess

from audit_running_balls import OUT,flights
from match_analysis import score_totals
from match_store import save
from player_context import system_prompt
from running_ball import GUIDE,briefing
from sampling_protocol import MENU_SUFFIX
from test_carry_pressure import improved
from test_restart_flight import ROOT,SCENARIO,CACHE,fixtures,qualification,twenty_clean_wins
from test_transition_handoff import settings


def measure(stage,mode,seeds,model):
    cfg=settings("original")
    if mode!="original":
        cfg["running_ball"]=dict(**model,approach=mode,system=system_prompt(12,SCENARIO,1,GUIDE)+MENU_SUFFIX)
    scores=[];counts=Counter()
    for game in fixtures(OUT/stage/mode,cfg,seeds):
        scores.append(game["score"])
        events=list(flights(game))
        counts.update(e["result"] for e in events)
        counts["goals_after_receipts"]+=len({e["goal"] for e in events if e["result"]=="other opponent" and e["goal"] is not None})
        if mode!="original":
            for i,r in enumerate(game["decisions"]):
                cue=briefing(game,i)
                if cue is not None:
                    assert r["reply"] in cue[1]
                    counts.update(choices=1,steered=r["reply"]==cue[1][1])
    return dict(**score_totals(scores),scores=scores,balls=counts)


def main():
    model=json.loads((OUT/"forecast.json").read_text())
    test=model.pop("metrics")["test"]["predicted_runner"]
    if test["correct"] <= test["nearest_correct"] or test["arrival_error_m"]>=test["fixed_seven_tick_error_m"]:
        save(OUT/"decision.json",dict(stopped="next-touch forecast failed validation"))
        return
    stages=dict(development=list(range(11313,11333)),confirmation=list(range(11333,11373)))
    compare(OUT,stages,("original","meet","screen"),lambda stage,mode,seeds:measure(stage,mode,seeds,model),
         "When an opponent has played a fast low ball toward our goal, use only the observed flight and current "
         "player movement to forecast who will touch it and when. Offer the usual native key or a step across "
         "a reachable pass, or cover just goal-side of the likely receiver. Only Inkling chooses the button. "
         "Require more clean wins or fewer goals conceded with both metrics at least as good, at least 85% of "
         "the baseline attack and within one win, on 20 then 40 matches before a new medium qualification.")


def compare(destination,stages,names,measure_matches,method):
    destination.mkdir(exist_ok=True)
    save(destination/"design.json",dict(stages=stages,method=method))
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=len(names)) as pool:
            jobs={m:pool.submit(measure_matches,stage,m,seeds) for m in names}
            result={m:j.result() for m,j in jobs.items()}
        save(destination/f"{stage}.json",result)
        print(stage,{k:[r[v] for v in ("wins","clean_wins","goals_for","goals_against","balls")] for k,r in result.items()},flush=True)
        eligible=[m for m in names[1:] if result[m]["balls"].get("steered") and improved(result[m],result["original"])]
        if not eligible:
            save(destination/"decision.json",dict(stopped=stage))
            return
        winner=max(eligible,key=lambda m:(result[m]["clean_wins"],-result[m]["goals_against"],result[m]["goals_for"]))
        names=("original",winner)
    source=destination/"confirmation"/winner
    subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*[str(source/f"match-{s}.json") for s in seeds[::15]],
                    "--cache",str(CACHE)],cwd=ROOT,check=True)
    folder,r=qualification(source,"medium")
    if r["passed"] and twenty_clean_wins(r["scores"]):
        qualification(folder,"hard")


if __name__=="__main__":
    main()
