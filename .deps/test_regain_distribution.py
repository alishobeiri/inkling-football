"""Measure a clearance or outlet prompt in full matches only after the action transfers in replays."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import time

from audit_new_qualifications import audit
from branch_runner_or_carrier import PARENT, SCENARIO
from defensive_switch import SWITCH_RULES
from match_analysis import score_totals
from match_store import save
from player_context import system_prompt
from regain_distribution import briefing
from replay_risky_regains import OUT as SOURCE
from sampling_protocol import MENU_SUFFIX
from test_restart_flight import fixtures, qualification, twenty_clean_wins

OUT=SOURCE/"hosted"
SYSTEM=system_prompt(12,SCENARIO,1,
    "We defend the left goal. You just won the ball under pressure. Look for a short outlet if the teammate "
    "and the passing lane are free. If a safe pass is unavailable, consider clearing upfield. A defender may "
    "tackle during the kick or the turn. Check what actually happened. Choose one displayed button.")+"\n"+SWITCH_RULES+MENU_SUFFIX


def read(path):
    limit=time.monotonic()+2400
    while not path.exists():
        if time.monotonic()>limit:
            raise TimeoutError(str(path))
        time.sleep(4)
    return json.loads(path.read_text())


def eligible(a,b):
    if a.get("gf",0)<.9*b["gf"] or a.get("ga",0)>b["ga"]:
        return False
    return (a.get("ga",0)<b["ga"] or a.get("teammate",0)>b["teammate"] and
            a.get("out_of_third",0)>=b["out_of_third"] and a.get("opponent",0)<b["opponent"])


def evaluate(stage,mode,seeds,folder=OUT):
    fs=json.loads((PARENT/"features.json").read_text())
    if mode!="usual":
        fs["regain_distribution"]=dict(system=SYSTEM,mode=mode)
    scores,c=[],Counter()
    for g in fixtures(folder/stage/mode,fs,seeds):
        scores.append(g["score"])
        if mode=="usual":
            continue
        for i,r in enumerate(g["decisions"]):
            if cue:=briefing(g,i):
                key=r["reply"]
                assert key in cue[1]
                c[cue[2]]+=1
                if cue[2]=="opening":
                    c["chosen_"+key]+=1
                    c["preferred"]+=key==cue[3]
    return dict(**score_totals(scores),choices=c)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    stages=dict(development=list(range(13371,13383)),confirmation=list(range(13383,13423)))
    save(OUT/"design.json",dict(seeds=stages,system=SYSTEM,rule=(
        "On the first 40 ordinary replay matches screen each fixed method and the visible-lane pass/loft "
        "rule. Keep no more than three methods, prioritizing fewer concessions, then more goals for our team, "
        "then more next touches by teammates. Require at least 90% of original goals and fewer concessions, "
        "or equal concessions with more teammate receipts, fewer opponent receipts and preserved exits. "
        "Apply the same minimum on sixty held-out replay matches. Select by the original ranking, then test "
        "the best surviving tactic in full games with Inkling deciding every button at every risky regain. "
        "Require no worse wins or defensive totals, better clean wins or concessions and 90% of goals scored.")))
    modes=None
    for stage in stages:
        reports=read(SOURCE/(stage+".json"))["all"]|read(SOURCE/"shot-clearance"/(stage+".json"))["totals"]
        b=reports["usual"]
        ordered=sorted((m for m in reports if m!="usual"),key=lambda m:(reports[m].get("ga",0),
             -reports[m].get("gf",0),-reports[m].get("teammate",0),m))
        modes=[m for m in (ordered if modes is None else modes) if eligible(reports[m],b)][:3]
        print(stage,"eligible replays",modes,flush=True)
        save(OUT/(stage+"-replay-selection.json"),dict(candidates=modes,results=reports))
        if not modes:
            break
    if not modes:
        save(OUT/"decision.json",dict(stopped="paired replays",stage=stage))
    else:
        chosen=modes[0]
        for stage,seeds in stages.items():
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs={m:pool.submit(evaluate,stage,m,seeds) for m in ("usual",chosen)}
                r={m:j.result() for m,j in jobs.items()}
            save(OUT/(stage+".json"),r)
            print(stage,"full matches",r,flush=True)
            a,b=r[chosen],r["usual"]
            if not (a["choices"]["preferred"] and a["wins"]>=b["wins"] and a["goals_for"]>=.9*b["goals_for"]
                    and a["clean_wins"]>=b["clean_wins"] and a["goals_against"]<=b["goals_against"]
                    and (a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"])):
                save(OUT/"decision.json",dict(stopped=stage,mode=chosen))
                break
        else:
            folder,r=qualification(OUT/"confirmation"/chosen,"medium")
            audit(folder,PARENT,"paired-switch-only")
            save(OUT/"decision.json",dict(qualification=str(folder),selected=chosen))
            if r["passed"] and twenty_clean_wins(r["scores"]):
                qualification(folder,"hard")
