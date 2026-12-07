"""Measure the cost of turnovers when Inkling changes its recovery plan selectively."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import sys

from audit_new_qualifications import audit
from audit_own_half_losses import examine
from match_analysis import score_totals
from match_store import save
from player_context import messages_at
from replay_ranked_recoveries import OUT as REPLAYS
from replay_scoring_regains import LATEST
from test_archived_tactics_together import acceptable
from test_recovery_read import features
from test_regain_distribution import read
from test_restart_flight import fixtures, qualification, twenty_clean_wins

OUT=REPLAYS/"full-matches"


def play(stage,mode,seeds,selector):
    fs=json.loads((LATEST/"features.json").read_text())
    if mode=="targeted":
        fs["recovery_sequence"]=dict(**features("ranked")["recovery_sequence"],**selector)
    scores=[]
    counts=Counter()
    for g in fixtures(OUT/stage/mode,fs,seeds):
        scores.append(g["score"])
        lost,_=examine(g)
        counts.update(own_half_losses=len(lost),goals_after_loss=sum(e["goal"] for e in lost))
        if mode=="targeted":
            counts["shown"]+=sum(messages_at(g,i)[0]["content"]==fs["recovery_sequence"]["system"]
                                 for i in range(len(g["decisions"])))
    return dict(**score_totals(scores),possession=counts)


if __name__=="__main__":
    if sys.argv[1:] in (["--phase"],["--receiver-goals"]):
        from replay_recovery_phases import OUT as REPLAYS
        receiver_goals=sys.argv[1]=="--receiver-goals"
        if receiver_goals:
            REPLAYS=REPLAYS/"goals-first"
        OUT=REPLAYS/"full-matches"
        decision=read(REPLAYS/"decision.json")
        selector=dict(phase=decision["eligible"][0]) if decision["eligible"] else None
        first=14115 if receiver_goals else 14055
    else:
        decision=read(REPLAYS/"decision.json")
        selector=dict(where=decision["chosen"]) if decision["passed"] else None
        first=13995
    if selector and decision["stage"]=="confirmation":
        OUT.mkdir(exist_ok=True)
        stages=dict(development=list(range(first,first+20)),confirmation=list(range(first+20,first+60)))
        save(OUT/"design.json",dict(seeds=stages,source=str(LATEST),selector=selector,method="Use the latest "
             "freshly audited offside-aware player in both arms. Add the recovery sequence only for the "
             "situation selected and confirmed in matched native replays. Require no more goals conceded "
             "following own-half loss, no fewer wins or clean wins, same or lower total goals against and "
             "90 percent of baseline scoring, improving clean wins or goals against. Repeat on forty "
             "held-out seeds before a fresh qualification."))
        for stage,seeds in stages.items():
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs={m:pool.submit(play,stage,m,seeds,selector) for m in ("regular","targeted")}
                a,b=jobs["targeted"].result(),jobs["regular"].result()
            passed=(a["possession"]["shown"]>0 and acceptable(a,b) and
                    a["possession"]["goals_after_loss"]<=b["possession"]["goals_after_loss"])
            save(OUT/(stage+".json"),dict(targeted=a,regular=b,passed=passed))
            print(stage,a,b,passed,flush=True)
            if not passed:
                save(OUT/"decision.json",dict(stopped=stage))
                break
        else:
            folder,result=qualification(OUT/"confirmation/targeted","medium")
            audit(folder,LATEST,"paired-offside-player")
            save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
            if result["passed"] and twenty_clean_wins(result["scores"]):
                qualification(folder,"hard")
    else:
        print("Matched replays did not qualify a situation for full games.",flush=True)
