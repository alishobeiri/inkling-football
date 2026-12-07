"""Compare drawing a challenger before passing and an immediate outlet from the same openings."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess

from audit_new_qualifications import audit
from branch_guard_receiver import CACHE,PARENT,ROOT,SCENARIO
from circulation import GUIDE,briefing
from circulation_timing import briefing as timing_briefing
from defensive_switch import SWITCH_RULES
from match_analysis import score_totals
from match_store import save
from passing_reward import passing_stats
from player_context import system_prompt
from sampling_protocol import MENU_SUFFIX
from test_restart_flight import fixtures,qualification,twenty_clean_wins

OUT=ROOT/"runs/tinker-imitation/concession-risk/circulation"
SYSTEM=system_prompt(12,SCENARIO,1,GUIDE)+"\n"+SWITCH_RULES+MENU_SUFFIX


def receipt(rows,i,metrics,target):
    s=rows[i]["state"]
    n=s["active"]
    for row in rows[i+1:i+41]:
        z=row["state"]
        if z["mode"]!="normal" or z["score"]!=s["score"]:
            break
        side,shirt=z["possession"]
        if side==1:
            metrics["opponent_first"]+=1
            return
        if side==0 and shirt!=n:
            metrics["teammate_first"]+=1
            metrics["intended_receiver"]+=shirt==target
            return
    metrics["unresolved"]+=1


def measure(stage,mode,seeds):
    fs=json.loads((PARENT/"features.json").read_text())
    read=briefing
    if mode!="original":
        key="circulation_timing" if mode in ("coast","settle") else "circulation"
        fs[key]=dict(mode=mode,system=SYSTEM)
        if key=="circulation_timing":
            read=timing_briefing
    scores,metrics,passes=[],Counter(),Counter()
    for g in fixtures(OUT/stage/mode,fs,seeds):
        rows=g["decisions"]
        scores.append(g["score"])
        passes.update(passing_stats(g))
        for i,r in enumerate(rows):
            s=r["state"]
            if s["score"][0]<=s["score"][1] or s["mode"]!="normal":
                continue
            metrics["leading_open_play_ticks"]+=1
            metrics["opponent_control_ticks"]+=s["possession"][0]==1
            if mode=="original" or not (cue:=read(g,i)):
                continue
            info=cue[2]
            reply=r["reply"]
            assert reply in cue[1]
            phase=info["phase"]
            metrics[phase+"_offered"]+=1
            metrics[phase+"_chosen"]+=reply==info["key"]
            if phase=="opening" and reply==info["key"]:
                metrics["plans_started"]+=1
            if reply=="p" and phase in ("opening","draw","release"):
                metrics["pass_inputs"]+=1
                receipt(rows,i,metrics,info["target"])
    return dict(**score_totals(scores),scores=scores,actions=metrics,passing=passes)


def eligible(a,b):
    return (a["wins"]>=b["wins"] and a["goals_for"]>=.9*b["goals_for"] and
            a["clean_wins"]>=b["clean_wins"] and a["goals_against"]<=b["goals_against"] and
            (a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"]) and
            a["actions"]["pass_inputs"]>0 and a["actions"]["intended_receiver"]>0)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    stages=dict(development=list(range(13163,13175)),confirmation=list(range(13175,13215)))
    save(OUT/"design.json",dict(stages=stages,system=SYSTEM,reason="In the latest qualification 11 of 12 "
         "concessions followed loss of our open-play possession. Sprint was held on each last touch. "
         "At a stable possession while ahead in build-up, give Inkling an outlet with a second open teammate. "
         "Compare playing the short pass immediately with slowing first and deciding when to release. "
         "Preserve the ordinary player whenever the plan does not apply. Select on 12 new medium matches, "
         "confirm on 40, then qualify on 20 unused seeds. Require better clean wins or concessions with no "
         "regression in the other, no lost wins, at least 90% of goals scored and verified passes to intended "
         "recipients. Reserve hard for twenty clean medium wins."))
    modes=["original","immediate","draw"]
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            jobs={m:pool.submit(measure,stage,m,seeds) for m in modes}
            result={m:v.result() for m,v in jobs.items()}
        save(OUT/(stage+".json"),result)
        print(stage,{m:[r[k] for k in ("wins","clean_wins","goals_for","goals_against","actions")] for m,r in result.items()},flush=True)
        candidates=[m for m in modes if m!="original" and eligible(result[m],result["original"])]
        if not candidates:
            save(OUT/"decision.json",dict(stopped=stage))
            break
        selected=max(candidates,key=lambda m:(result[m]["clean_wins"],-result[m]["goals_against"],result[m]["goals_for"]))
        modes=["original",selected]
        if stage=="confirmation":
            source=OUT/stage/selected
            subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",str(source/f"match-{seeds[0]}.json"),
                            "--cache",str(CACHE)],cwd=ROOT,check=True)
            folder,result=qualification(source,"medium")
            audit(folder,PARENT,"paired-switch-only")
            save(OUT/"decision.json",dict(selected=selected,qualification=str(folder)))
            if result["passed"] and twenty_clean_wins(result["scores"]):
                qualification(folder,"hard")
