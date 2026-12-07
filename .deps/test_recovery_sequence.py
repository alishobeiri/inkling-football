"""Test whether the hosted player carries a recovery plan through the receiver's first touch."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from central_regain import regain
from fit_recovery_sequence import OUT
from match_analysis import score_totals
from match_store import save
from phase_controls import keys_for, options
from recovery_sequence import messages
from replay_pressured_kicks import kick_outcome
from sampling_protocol import MENU_SUFFIX, displayed_keys
from test_archived_tactics_together import acceptable
from test_central_regain import BASE
from test_restart_flight import fixtures, qualification, twenty_clean_wins

SYSTEM = ("You control @ for one tenth of a second. Attack right. A contested recovery continues until "
          "the receiver settles it. Similar plays suggest two buttons for the current player. Pick the "
          "one that fits the phase and protects the ball while creating an outlet. Directions and sprint "
          "stay held. Reply with one listed key."+MENU_SUFFIX)


def play(stage, mode, seeds, estimate):
    fs = json.loads((BASE/"features.json").read_text())
    if mode == "sequence":
        fs["recovery_sequence"] = dict(system=SYSTEM,path=estimate["path"],sha256=estimate["sha256"])
    scores, counts = [], Counter()
    for g in fixtures(OUT/stage/mode, fs, seeds):
        scores.append(g["score"])
        rows = g["decisions"]
        states = [r["state"] for r in rows] + [g["final_state"]]
        for i,r in enumerate(rows):
            if i+150 < len(states) and regain(rows,i):
                counts.update(cases=1, **kick_outcome(states[i:i+151]))
            if mode == "sequence" and (m:=messages(g,i)):
                keys = displayed_keys(m[1]["content"],keys_for(*options(fs)))
                assert r["reply"] in keys
                counts.update(shown=1, preferred=r["reply"]==next(iter(keys)))
    return dict(**score_totals(scores), recoveries=counts)


if __name__=="__main__":
    estimate=json.loads((OUT/"validation.json").read_text())
    assert estimate["usable"]
    stages = dict(development=list(range(13875,13895)),confirmation=list(range(13895,13935)))
    save(OUT/"match-design.json",dict(seeds=stages,system=SYSTEM,method="Same hosted player and seeds "
         "with and without the short memory and action rankings. Require at least as many wins and clean wins, "
         "no extra concessions, at least 90 percent of baseline goals and a strict gain in clean wins or "
         "goals conceded. Also require a lower fraction of quick giveaways at contested central recoveries. "
         "Only after confirmation, open a fresh twenty-game medium qualification."))
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {m:pool.submit(play,stage,m,seeds,estimate) for m in ("regular","sequence")}
            a,b = jobs["sequence"].result(),jobs["regular"].result()
        c,d = a["recoveries"],b["recoveries"]
        passed = c["shown"]>0 and acceptable(a,b) and c["early_giveaway"]*d["cases"]<d["early_giveaway"]*c["cases"]
        save(OUT/(stage+".json"),dict(sequence=a,regular=b,passed=passed))
        print(stage,a,b,passed,flush=True)
        if not passed:
            save(OUT/"decision.json",dict(stopped=stage))
            break
    else:
        folder,result=qualification(OUT/"confirmation/sequence","medium")
        audit(folder,BASE,"paired-original-receiver")
        save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
        if result["passed"] and twenty_clean_wins(result["scores"]):
            qualification(folder,"hard")
