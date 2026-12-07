"""Test the nearby runner/carrier choice in full games after independent replay confirmation."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import time

from assigned_duel import briefing, latest_opening
from audit_new_qualifications import audit
from branch_runner_or_carrier import OUT as PROJECT, PARENT, SCENARIO, groups, points
from defensive_switch import SWITCH_RULES
from match_analysis import score_totals
from match_store import load_match, save
from player_context import system_prompt
from pressure_controls import PRESSURE_RULES
from sampling_protocol import MENU_SUFFIX
from test_restart_flight import fixtures, qualification, twenty_clean_wins

OUT = PROJECT/"hosted"
GUIDE = ("You control @. A short pressing run can close the passer before he can supply a runner. "
         "If help is closer and the runner is uncovered, go goal-side with him. "
         "End your press if the ball gets away. Choose one displayed native button.")
SYSTEM = "\n".join((system_prompt(12,SCENARIO,1,GUIDE),PRESSURE_RULES,SWITCH_RULES))+MENU_SUFFIX


def eligible(mode, result):
    a,b = result[mode],result["usual"]
    if mode == "role":
        return (a["gf"] >= b["gf"] and a["ga"] <= b["ga"] and a["received"] <= b["received"]
                and (a["ga"] < b["ga"] or a["received"] < b["received"]))
    return (a["ga"] < b["ga"] and a["gf"] >= .9*b["gf"] and a["regained"] >= .95*b["regained"] and
            a["received"] <= b["received"])


def evaluate(stage,name,seeds):
    fs = json.loads((PARENT/"features.json").read_text())
    if name != "original":
        fs["assigned_duel"] = dict(system=SYSTEM,mode=name)
    scores, counts = [], Counter()
    for game in fixtures(OUT/stage/name,fs,seeds):
        scores.append(game["score"])
        if name == "original":
            continue
        for i,r in enumerate(game["decisions"]):
            if cue:=briefing(game,i):
                _,options,phase,pref = cue
                key = r["reply"]
                assert key in options
                counts[phase]+=1
                if phase == "opening":
                    counts["pressed"]+=key=="c"
                    counts["took_advice"]+=key==pref
                    if key=="c" and i+1<len(game["decisions"]):
                        nxt = game["decisions"][i+1]["state"]
                        if nxt["score"]==r["state"]["score"] and nxt["mode"]=="normal":
                            assert "pressure" in nxt["sticky"]
    return dict(**score_totals(scores),choices=counts)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    stages = dict(development=list(range(13319,13331)),confirmation=list(range(13331,13371)))
    save(OUT/"design.json",dict(stages=stages,system=SYSTEM,method=(
        "The trigger is exactly the same first viable carrier/runner choice per 150-tick cooldown as in "
        "the position replays. Compare the fixed role and pressure-first variants only if eligible in "
        "both replay sets. Pressure-first must reduce concessions, keep 90% of goals, 95% of recoveries, "
        "and not increase the runner's receptions. The fixed role uses its original replay gate. "
        "In full games the hosted player chooses the native button at each step, including whether to "
        "abandon the instruction. Require improved clean wins or goals conceded, no worse other defensive "
        "measure or wins, at least 90% of goals scored, and verified use of pressure.")))
    # The cached scheduler must return the exact archived locations even when revisiting earlier decisions.
    for path in groups()["train"][:3]:
        game=load_match(path)
        rows=game["decisions"]
        starts=set(points(game,False))
        assert {i for i in range(len(rows)-150) if latest_opening(rows,i)==i} == starts
        assert {i for i in reversed(range(len(rows)-150)) if latest_opening(rows,i)==i} == starts
    deadline=time.monotonic()+1800
    while not (PROJECT/"confirmation.json").exists():
        if (PROJECT/"decision.json").exists() or time.monotonic()>=deadline:
            raise RuntimeError("Confirmation replay data unavailable")
        time.sleep(4)
    stagescores=[json.loads((PROJECT/(stage+".json")).read_text())["totals"] for stage in stages]
    modes=[m for m in ("role","press") if all(eligible(m,v) for v in stagescores)]
    if not modes:
        save(OUT/"decision.json",dict(stopped="position replays"))
    else:
        for stage,seeds in stages.items():
            with ThreadPoolExecutor(max_workers=1+len(modes)) as pool:
                jobs={m:pool.submit(evaluate,stage,m,seeds) for m in ["original",*modes]}
                results={m:j.result() for m,j in jobs.items()}
            save(OUT/(stage+".json"),results)
            b=results["original"]
            modes=[m for m in modes if (v:=results[m])["choices"]["pressed"] and v["wins"]>=b["wins"]
                   and v["clean_wins"]>=b["clean_wins"] and v["goals_against"]<=b["goals_against"]
                   and v["goals_for"]>=.9*b["goals_for"] and (v["clean_wins"]>b["clean_wins"]
                                                            or v["goals_against"]<b["goals_against"])]
            print(stage,results,modes,flush=True)
            if not modes:
                save(OUT/"decision.json",dict(stopped=stage))
                break
            modes=[max(modes,key=lambda m:(results[m]["clean_wins"],-results[m]["goals_against"],results[m]["goals_for"]))]
        else:
            folder,r=qualification(OUT/"confirmation"/modes[0],"medium")
            audit(folder,PARENT,"paired-switch-only")
            save(OUT/"decision.json",dict(selected=modes[0],qualification=str(folder)))
            if r["passed"] and twenty_clean_wins(r["scores"]):
                qualification(folder,"hard")
