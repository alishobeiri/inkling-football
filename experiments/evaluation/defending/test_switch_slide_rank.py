"""Test the existing own-half slide ranking on the frozen player that can switch defenders."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from action_availability import distant_slide
from audit_new_qualifications import audit
from audit_turnover_steps import events,totals
from match_analysis import score_totals
from match_store import save
from passing_reward import passing_stats
from test_restart_flight import ROOT,fixtures,qualification,twenty_clean_wins
from verify_switch_pressure import PARENT

OUT = ROOT/"runs/tinker-imitation/concession-risk/turnover-first-steps/held-sprint-handoff/own-half-slide-ranking"


def measure(stage,name,seeds):
    fs = json.loads((PARENT/"features.json").read_text())
    if name == "ranked":
        fs["action_availability"] = "slide_reach_own_half"
    score, movement, plays, passes = [],[],Counter(),Counter()
    for g in fixtures(OUT/stage/name,fs,seeds):
        score.append(g["score"])
        movement.extend(events(g))
        passes.update(passing_stats(g))
        for r in g["decisions"]:
            if r["reply"] == "t":
                plays["distant_own_half"] += distant_slide(r["state"],"slide_reach_own_half")
            plays["switches"] += r["reply"] == "w"
    return dict(**score_totals(score),actions=plays,scores=score,turnovers=totals(movement),passing=passes)


def main():
    OUT.mkdir(exist_ok=True)
    stages = dict(development=list(range(11733,11753)),confirmation=list(range(11753,11793)))
    save(OUT/"design.json",dict(parent=str(PARENT),stages=stages,method="Use the unchanged reachable-defender "
         "switch and lower the rank of a slide projected to stay over seven metres away throughout the next "
         "four ticks in our own half. Require at least as many wins and clean wins, no more conceded goals, "
         "at least 95% of baseline scoring, and fewer distant slide attempts. Require a strict gain in goals "
         "scored, clean wins, or goals conceded at both 20 and 40 matches before an unused qualification."))
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {k:pool.submit(measure,stage,k,seeds) for k in ("original","ranked")}
            report = {k:j.result() for k,j in jobs.items()}
        save(OUT/(stage+".json"),report)
        a,b = report["ranked"],report["original"]
        advance = (a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"] and a["goals_against"]<=b["goals_against"]
                   and a["goals_for"]>=.95*b["goals_for"] and a["actions"]["distant_own_half"]<b["actions"]["distant_own_half"]
                   and (a["goals_for"]>b["goals_for"] or a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"]))
        print(stage,{k:[v[m] for m in ("wins","clean_wins","goals_for","goals_against","actions")] for k,v in report.items()},flush=True)
        if not advance:
            save(OUT/"decision.json",dict(stopped=stage))
            return
    p,r = qualification(OUT/"confirmation/ranked","medium")
    audit(p,PARENT,"paired-switch-only")
    save(OUT/"decision.json",dict(qualification=str(p)))
    if r["passed"] and twenty_clean_wins(r["scores"]):
        qualification(p,"hard")


if __name__ == "__main__":
    main()
