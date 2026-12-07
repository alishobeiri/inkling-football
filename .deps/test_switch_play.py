"""Test direct switches to the far flank and short passes inside against identical full medium fixtures."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import subprocess

from test_restart_flight import ROOT, CACHE, SOURCE, SCENARIO, config, fixtures, qualification, twenty_clean_wins
from match_store import save
from match_analysis import score_totals
from passing_reward import passing_stats
from player_context import system_prompt
from sampling_protocol import MENU_SUFFIX
from switch_play import GUIDE, briefing, initial

OUT=SOURCE.parents[2]/"switch-of-play"
SYSTEM=system_prompt(12,SCENARIO,1,GUIDE)+MENU_SUFFIX


def measure(stage,mode,seeds):
    fs=config("meet")
    if mode!="original":
        fs["switch_play"]=dict(mode=mode,system=SYSTEM)
    scores=[]
    passes=Counter()
    choices=Counter()
    for g in fixtures(OUT/stage/mode,fs,seeds):
        scores.append(g["score"])
        passes.update(passing_stats(g))
        if mode=="original":
            continue
        rows=g["decisions"]
        last_end=-1
        for i,r in enumerate(rows):
            cue=briefing(g,i)
            if cue is None:
                continue
            k=r["reply"]
            assert k in cue[1]
            choices["displayed"]+=1
            if i<last_end or k not in ("p","h"):
                continue
            follow=cue[0].startswith("You have aimed")
            plan=initial(g,i-1 if follow else i)
            if plan is None or plan[2][2]!=k or not follow and plan[1]!=k:
                continue
            choices["passes_attempted"]+=1
            end=min(i+45,len(rows)-1)
            s=r["state"]
            for t in range(i+1,end+1):
                st=rows[t]["state"]
                if st["mode"]!="normal" or st["score"]!=s["score"] or st["possession"][0]==1:
                    end=t
                    break
                if st["possession"][0]==0 and st["possession"][1]!=s["active"]:
                    end=t
                    choices["reached_teammate"]+=1
                    choices["reached_intended"]+=st["possession"][1]==plan[2][3]
                    choices["reached_opposite_half_of_pitch"]+=s["ball"][1]*st["ball"][1]<0
                    break
            last_end=end
    return dict(**score_totals(scores),scores=scores,passing=passes,switches=choices)


def main():
    OUT.mkdir(exist_ok=True)
    stages={"development":list(range(11073,11093)),"confirmation":list(range(11093,11133))}
    save(OUT/"design.json",dict(stages=stages,
         method="When two opponents crowd our controlled winger, offer an aim and delivery to an onside teammate "
         "in space across the pitch. Compare the direct loft and the short inside outlet. Every aim and kick is "
         "chosen by Inkling; recheck the intended receiver and lane before offering the next action.",
         gate="Improve clean wins or goals against while holding the other, or improve goals scored with both "
         "defensive metrics at least as good. Allow at most one lost win and require 85% of normal goals for. "
         "Require a completed offered pass. Repeat on independent confirmation before fresh qualification."))
    arms=("original","far","inside")
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=len(arms)) as pool:
            jobs={k:pool.submit(measure,stage,k,seeds) for k in arms}
            report={k:j.result() for k,j in jobs.items()}
        save(OUT/f"{stage}.json",report)
        print(stage,{k:[r[n] for n in ("wins","clean_wins","goals_for","goals_against","switches")] for k,r in report.items()},flush=True)
        b=report["original"]
        eligible=[k for k in arms[1:] if (r:=report[k])["switches"]["reached_teammate"] and r["wins"]>=b["wins"]-1
                  and r["goals_for"]>=.85*b["goals_for"] and r["goals_against"]<=b["goals_against"]
                  and r["clean_wins"]>=b["clean_wins"] and (r["clean_wins"]>b["clean_wins"] or
                  r["goals_against"]<b["goals_against"] or r["goals_for"]>b["goals_for"])]
        if not eligible:
            save(OUT/"decision.json",dict(stopped=stage))
            return
        selected=max(eligible,key=lambda k:(report[k]["clean_wins"],-report[k]["goals_against"],report[k]["goals_for"]))
        arms=("original",selected)
    src=OUT/"confirmation"/selected
    subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*[str(src/f"match-{s}.json") for s in seeds[::15]],"--cache",str(CACHE)],check=True,cwd=ROOT)
    folder,r=qualification(src,"medium")
    if r["passed"] and twenty_clean_wins(r["scores"]):
        qualification(folder,"hard")


if __name__=="__main__":
    main()
