"""Separate local tracking and pressure from a supported high press on the same full medium games."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess

from audit_new_qualifications import audit
from branch_guard_receiver import CACHE, PARENT, ROOT, SCENARIO
from defensive_intent import GUIDE, briefing
from defensive_switch import SWITCH_RULES
from match_analysis import score_totals
from match_store import save
from player_context import system_prompt
from pressure_controls import PRESSURE_RULES
from press_continuation import briefing as continuation, calls
from sampling_protocol import MENU_SUFFIX
from test_restart_flight import fixtures, qualification, twenty_clean_wins

OUT = ROOT/"runs/tinker-imitation/concession-risk/defensive-intent"


def evaluate(stage,mode,seeds,root=OUT):
    base = json.loads((PARENT/"features.json").read_text())
    if mode!="original":
        system = "\n".join((system_prompt(12,SCENARIO,1,GUIDE),PRESSURE_RULES,SWITCH_RULES))+MENU_SUFFIX
        base["defensive_intent"] = dict(mode="high" if mode=="commit" else mode,system=system)
        if mode=="commit":
            base["press_continuation"] = True
    folder = root/stage/mode
    scores,observed = [],Counter()
    first_verified = None
    for game in fixtures(folder,base,seeds):
        scores.append(game["score"])
        if mode=="original":
            continue
        rows = game["decisions"]
        for i,r in enumerate(rows[:-1]):
            follow = continuation(game,i) if mode=="commit" else None
            cue = ((follow[0],follow[1],dict(phase=follow[2],button=follow[1][0])) if follow
                   else briefing(game,i))
            if not cue:
                continue
            key = r["reply"]
            assert key in cue[1]
            phase = cue[2]["phase"]
            observed[phase+"_opportunities"]+=1
            observed[phase+"_chosen"]+=key==cue[2]["button"]
            if mode=="commit" and phase=="screen" and key==cue[2]["button"]:
                _,start = calls(rows,i)
                if i-start>10:
                    observed["screening_after_one_second"]+=1
                if r["state"]["possession"][0]==1 and r["state"]["possession"]!=rows[start]["state"]["possession"]:
                    observed["screening_new_carrier"]+=1
            if key not in ("b","c"):
                continue
            held = "team_pressure" if key=="b" else "pressure"
            nxt = rows[i+1]["state"]
            assert held not in r["state"]["sticky"]
            if nxt["mode"]!="normal" or nxt["score"]!=r["state"]["score"]:
                continue
            assert held in nxt["sticky"]
            if key!="b" or phase=="renew":
                continue
            if first_verified is None:
                first_verified = (game["seed"],i)
            # Five seconds after the call, count the first high regain or escape to midfield.
            for following in rows[i+1:i+51]:
                z = following["state"]
                if z["mode"]!="normal" or z["score"]!=r["state"]["score"]:
                    break
                if z["possession"][0]==0:
                    observed["regained_high" if z["ball"][0]>=.30 else "regained_deeper"]+=1
                    break
                if z["possession"][0]==1 and z["ball"][0]<=0:
                    observed["escaped_into_our_half"]+=1
                    break
        if first_verified and not (folder/"first-high-press.json").exists():
            seed,tick = first_verified
            subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",str(folder/f"match-{seed}.json"),
                            "--cache",str(CACHE)],cwd=ROOT,check=True)
            save(folder/"first-high-press.json",dict(seed=seed,tick=tick,prompt=briefing(game,tick)[0],
                 reply=rows[tick]["reply"],next_sticky=rows[tick+1]["state"]["sticky"]))
    return dict(**score_totals(scores),scores=scores,actions=observed)


def better(a,b):
    return (a["goals_against"]<=b["goals_against"] and a["goals_for"]>=b["goals_for"]
            and a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"]
            and (a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"]))


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    stages = dict(development=list(range(12993,13013)),confirmation=list(range(13013,13053)))
    save(OUT/"design.json",dict(stages=stages,
         protocol="Compare the incumbent, active-run tracking and first-touch pressure, and the same policy "
                  "with supported pressure in their half after a back pass or wide reception. Give Inkling "
                  "the choice on each tick. Measure full-match goals and clean wins on identical seeds, "
                  "and audit the native teammate-pressure action. Advance only if both goal totals, wins "
                  "and clean wins hold up and concessions or clean wins improve. Adding the high press must "
                  "also beat local-only defense. Apply the same comparison on forty confirmation matches."))
    modes = ["original","local","high"]
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            jobs = {m:pool.submit(evaluate,stage,m,seeds) for m in modes}
            result = {m:f.result() for m,f in jobs.items()}
        save(OUT/(stage+".json"),result)
        print(stage,{m:[r[k] for k in ("wins","clean_wins","goals_for","goals_against","actions")] for m,r in result.items()},flush=True)
        eligible = [m for m in modes if m!="original" and better(result[m],result["original"])
                    and (m!="high" or result[m]["actions"].get("high_chosen",0)>0 and better(result[m],result["local"]))]
        if not eligible:
            save(OUT/"decision.json",dict(stopped=stage))
            break
        selected = max(eligible,key=lambda m:(result[m]["clean_wins"],-result[m]["goals_against"],result[m]["goals_for"]))
        modes = ["original","local","high"] if selected=="high" else ["original","local"]
        if stage=="confirmation":
            folder,r = qualification(OUT/stage/selected,"medium")
            audit(folder,PARENT,"paired-switch-only")
            save(OUT/"decision.json",dict(selected=selected,qualification=str(folder)))
            if r["passed"] and twenty_clean_wins(r["scores"]):
                qualification(folder,"hard")
