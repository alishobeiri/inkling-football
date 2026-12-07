"""Test easing sprint or cutting away from an imminent tackle while carrying in our own half."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import subprocess

from audit_attack_origins import origins
from match_analysis import score_totals
from match_store import save
from player_context import system_prompt
from sampling_protocol import MENU_SUFFIX
from test_carry_pressure import improved
from test_restart_flight import ROOT, CACHE, SCENARIO, fixtures, qualification, twenty_clean_wins
from test_transition_handoff import SOURCE, settings
from threatened_carry import GUIDE, briefing

OUT=ROOT/"runs/tinker-imitation/concession-risk/own-half-carries"


def measure(stage,mode,seeds):
    fs=settings("original")
    if mode!="original":
        fs["threatened_carry"]=dict(mode=mode,system=system_prompt(12,SCENARIO,1,GUIDE)+MENU_SUFFIX)
    scores=[]
    stats=Counter()
    for g in fixtures(OUT/stage/mode,fs,seeds):
        scores.append(g["score"])
        phases,_=origins(g)
        for phase in phases:
            if phase["origin"]=="lost control" and phase["start_x"]<0:
                stats.update(lost_carries=1,goals_after_loss=phase["goals"])
        if mode!="original":
            for t,row in enumerate(g["decisions"]):
                cue=briefing(g,t)
                if cue:
                    assert row["reply"] in cue[1]
                    stats.update(menu=1,intervention=row["reply"]!="5")
    return dict(**score_totals(scores),scores=scores,carrying=stats)


def main():
    OUT.mkdir(exist_ok=True)
    groups=dict(development=list(range(11253,11273)),confirmation=list(range(11273,11313)))
    save(OUT/"design.json",dict(groups=groups,parent=str(SOURCE),condition=
         "Open-play carrier in our half who has held possession for at least three prior ticks, sprint on, no recent "
         "kick and the normal preference is to maintain speed and heading. A defender is on course to close to 2.5 m "
         "in 0.5 seconds. Compare offering release sprint or a 45 degree cut that creates measurable room. "
         "Require fewer concessions or more clean wins with both measures at least as good, within one win and "
         "at least 85% of the parent's goals. Confirm on another forty fixtures before qualification."))
    modes=["original","brake","cut"]
    for stage,seeds in groups.items():
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            jobs={m:pool.submit(measure,stage,m,seeds) for m in modes}
            report={m:j.result() for m,j in jobs.items()}
        save(OUT/f"{stage}.json",report)
        print(stage,{k:[r[f] for f in ("wins","clean_wins","goals_for","goals_against","carrying")] for k,r in report.items()},flush=True)
        candidates=[m for m in modes[1:] if report[m]["carrying"].get("intervention") and improved(report[m],report["original"])]
        if not candidates:
            save(OUT/"decision.json",dict(stopped=stage))
            return
        winner=max(candidates,key=lambda m:(report[m]["clean_wins"],-report[m]["goals_against"],report[m]["goals_for"]))
        modes=["original",winner]
    source=OUT/"confirmation"/winner
    subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*[str(source/f"match-{s}.json") for s in seeds[::15]],
                    "--cache",str(CACHE)],cwd=ROOT,check=True)
    folder,result=qualification(source,"medium")
    if result["passed"] and twenty_clean_wins(result["scores"]):
        qualification(folder,"hard")


if __name__=="__main__":
    main()
