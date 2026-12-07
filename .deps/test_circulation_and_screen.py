"""Measure the interaction between drawing a challenger in possession and screening after a back pass."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from branch_guard_receiver import PARENT
from circulation import briefing as passing
from defensive_intent import briefing as defending
from match_analysis import score_totals
from match_store import save
from test_circulation import OUT as CIRCULATION
from test_defensive_intent import OUT as DEFENDING
from test_restart_flight import fixtures, qualification, twenty_clean_wins

OUT = CIRCULATION / "paired-backpass-screen"
CONTROL = json.loads((PARENT/"features.json").read_text())
ATTACK = json.loads((CIRCULATION/"confirmation/draw/features.json").read_text())
DEFENSE = json.loads((DEFENDING/"back-pass-only/confirmation/backpass_screen/features.json").read_text())
assert {k:v for k,v in ATTACK.items() if k!="circulation"} == CONTROL
assert {k:v for k,v in DEFENSE.items() if k!="defensive_intent"} == CONTROL
CONFIG = dict(original=CONTROL, draw=ATTACK, screen=DEFENSE,
              both=dict(ATTACK, defensive_intent=DEFENSE["defensive_intent"]))


def evaluate(stage, name, seeds):
    fs = CONFIG[name]
    scores, counts = [], Counter()
    for g in fixtures(OUT/stage/name, fs, seeds):
        scores.append(g["score"])
        for i,r in enumerate(g["decisions"]):
            if "circulation" in fs and (cue:=passing(g,i)) and cue[2]["phase"] == "opening":
                counts["slowed"] += r["reply"] == cue[2]["key"]
            if "defensive_intent" in fs and (cue:=defending(g,i)) and cue[2]["phase"] == "screen_only":
                counts["screened"] += r["reply"] == cue[2]["button"]
    return dict(**score_totals(scores),choices=counts)


def advance(results):
    candidate = results["both"]
    reference = results["original"]
    return (all(candidate["wins"] >= v["wins"] and candidate["clean_wins"] >= v["clean_wins"]
                and candidate["goals_against"] <= v["goals_against"] for v in results.values())
            and candidate["goals_for"] >= .9*reference["goals_for"]
            and (candidate["clean_wins"] > reference["clean_wins"] or candidate["goals_against"] < reference["goals_against"])
            and candidate["choices"]["slowed"] and candidate["choices"]["screened"])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    groups = dict(development=list(range(13267,13279)), confirmation=list(range(13279,13319)))
    save(OUT/"design.json",dict(groups=groups,design=(
        "A two-by-two paired medium comparison. While leading, the player may reduce speed before playing "
        "through a triangle. When the other side plays backward, it may screen the forward outlet high "
        "upfield without summoning a second presser. Each cue increased clean wins in an earlier 40-game "
        "comparison but fell short in its fresh test. To qualify the combination, require authentic choices "
        "from both, no worse wins, clean wins or concessions than any of the three controls, a defensive "
        "improvement against the original, and at least 90% of its goals. Test the same rule on 40 more.")))
    for stage,seeds in groups.items():
        with ThreadPoolExecutor(max_workers=len(CONFIG)) as pool:
            jobs = {m:pool.submit(evaluate,stage,m,seeds) for m in CONFIG}
            scores = {m:j.result() for m,j in jobs.items()}
        save(OUT/(stage+".json"),scores)
        print(stage,scores,flush=True)
        if not advance(scores):
            save(OUT/"decision.json",dict(stopped=stage))
            break
    else:
        folder,result = qualification(OUT/"confirmation/both","medium")
        audit(folder,PARENT,"paired-switch-only")
        save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
        if result["passed"] and twenty_clean_wins(result["scores"]):
            qualification(folder,"hard")
