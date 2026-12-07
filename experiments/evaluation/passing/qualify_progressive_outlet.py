"""Take the strongest replicated onside-outlet policy into the existing qualification ladder."""
from pathlib import Path
import json
from compare_clean_defenses import frozen_json
from match_store import save
from qualify_defensive_trials import qualification,twenty_clean_wins
from test_progressive_onside_outlet import OUT

PROFILES=("keep-aim-through-contact","tap-before-turning")


def prepare():
    frozen_json(OUT/"qualification-rule.json",dict(rule="Require the passing and score criteria to replicate on both distinct 20-game comparisons. If both prompts meet those criteria, select by pooled clean wins, fewer conceded, more scored, then fewer offsides. Run a single official medium qualification with independently drawn unused seeds. Proceed to hard only after 20 verified medium wins without conceding."))


def main():
    prepare()
    eligible=[]
    candidates=list(PROFILES)
    score_profile="tap-before-turning/two-goal-lead"
    if (OUT/score_profile/"full-matches/development.json").is_file():
        candidates.append(score_profile)
    for name in candidates:
        d=OUT/name/"full-matches"
        dev=json.loads((d/"development.json").read_text())
        if not dev["passed"]:continue
        confirm=json.loads((d/"confirmation.json").read_text())
        if not confirm["passed"]:continue
        for stage in ("development","confirmation"):
            for m in ("usual","outlet"):
                checks=json.loads((d/stage/(m+"-verified.json")).read_text())
                assert len(checks)==20 and all(r["verified_decisions"]==3001 for r in checks)
        arms=[t["scores"]["outlet"] for t in (dev,confirm)]
        rank=tuple(sum(sign*a[k] for a in arms) for k,sign in (("clean_wins",1),("goals_against",-1),("goals_for",1)))
        eligible.append(((*rank,-sum(t["passing"]["outlet"]["offsides"] for t in (dev,confirm))),name,d/"confirmation/medium/outlet"))
    if not eligible:
        save(OUT/"qualification-decision.json",dict(selected=None));print("No replicated candidate.",flush=True);return
    _,name,src=max(eligible);medium,result=qualification(src,"medium")
    decision=dict(selected=name,medium=str(medium),medium_result=result)
    save(OUT/"qualification-decision.json",decision)
    print(name, "medium", result["wins"],result["clean_wins"],result["goals_for"],result["goals_against"],flush=True)
    if result["passed"] and twenty_clean_wins(result["scores"]):
        hard,h=qualification(medium,"hard")
        decision.update(hard=str(hard),hard_result=h);save(OUT/"qualification-decision.json",decision)
        print("hard",h["wins"],h["clean_wins"],flush=True)


if __name__=="__main__":main()
