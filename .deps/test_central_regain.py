"""Test first-touch decisions and nearby outlets under central pressure in full medium matches."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from audit_new_qualifications import audit
from audit_own_half_losses import OUT as PROJECT
from central_regain import briefing
from match_analysis import score_totals
from match_store import save
from own_half_possessions import own_half_outcomes
from replay_pressured_kicks import kick_outcome
from test_possession_followup import OUT as RECEIVER
from test_restart_flight import fixtures, qualification, twenty_clean_wins

OUT = PROJECT / "hosted-central-first-touch"
BASE = RECEIVER / "goals-confirmation/receiver"
SYSTEM = ("You play single-player football. We defend left and attack right. You just won the ball in "
          "our half with an opponent close. Secure the first touch. If there is a clear short lane to "
          "a teammate with space, you can pass sideways, backwards or forwards. If a kick would be "
          "rushed, take the ball away from the challenger. Choose one displayed button. "
          "Reply with exactly its single character.")


def play(group, mode, seeds):
    features = json.loads((BASE / "features.json").read_text())
    cue_features = dict(features,central_regain=dict(system=SYSTEM))
    if mode == "first-touch":
        features = cue_features
    scores = []
    territory, choices = Counter(), Counter()
    for g in fixtures(OUT/group/mode, features, seeds):
        scores.append(g["score"])
        territory.update(own_half_outcomes(g))
        actual = dict(g, features=cue_features)
        rows = g["decisions"]
        for i, row in enumerate(rows):
            cue = briefing(actual,i)
            if not cue:
                continue
            _, keys, phase, facts = cue
            if mode == "first-touch":
                assert row["reply"] in keys
            if phase != "first" or i + 150 >= len(rows):
                continue
            choices.update(cases=1, shaped_touch=row["reply"]==facts["touch"],
                           short_to_outlet=row["reply"]=="p" and facts["target"] is not None,
                           available_outlet=facts["target"] is not None)
            choices.update(kick_outcome([r["state"] for r in rows[i:i+151]]))
    return dict(**score_totals(scores),territory=territory,choices=choices)


if __name__ == "__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    stages = dict(development=list(range(13531,13547)),confirmation=list(range(13547,13587)))
    save(OUT/"design.json",dict(seeds=stages,system=SYSTEM,method="Compare the verified receiver player with "
         "the same player given the direction and distance of the nearest challenger, an available short "
         "outlet, and the option to turn into space after a central own-half regain within three metres. "
         "Inkling chooses every button. Keep the side's regular instructions outside this position. "
         "Require a lower three-second own-half giveaway rate among eligible regains, no fewer wins, "
         "no more conceded, at least 90% of goals scored, and more clean wins or fewer goals conceded. "
         "Repeat this criterion on 40 unused seeds before a fresh 20-clean-win medium qualification."))
    for stage, seeds in stages.items():
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs={m:pool.submit(play,stage,m,seeds) for m in ("regular","first-touch")}
            result={m:j.result() for m,j in jobs.items()}
        b,a=result["regular"],result["first-touch"]
        v,w=a["choices"],b["choices"]
        passed=(min(v["cases"],w["cases"])>0 and v["early_giveaway"]*w["cases"] < w["early_giveaway"]*v["cases"]
                and a["wins"]>=b["wins"] and a["goals_against"]<=b["goals_against"]
                and a["goals_for"]>=.9*b["goals_for"]
                and (a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"]))
        save(OUT/(stage+".json"),dict(results=result,passed=passed))
        print(stage,result,passed,flush=True)
        if not passed:
            save(OUT/"decision.json",dict(stopped=stage))
            break
    else:
        folder, result = qualification(OUT/"confirmation/first-touch","medium")
        audit(folder,BASE,"paired-original-receiver")
        save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
        if result["passed"] and twenty_clean_wins(result["scores"]):
            qualification(folder,"hard")
