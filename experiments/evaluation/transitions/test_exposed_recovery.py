"""Evaluate the cost of making the last defender's passing risk visible to hosted Inkling."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from audit_own_half_losses import examine,OUT as PROJECT
from exposed_recovery import first_touch,messages
from match_analysis import score_totals
from match_store import save
from phase_controls import keys_for,options
from replay_scoring_regains import LATEST
from sampling_protocol import MENU_SUFFIX,displayed_keys
from test_archived_tactics_together import acceptable
from test_restart_flight import fixtures,qualification,twenty_clean_wins

OUT=PROJECT/"exposed-first-touch"
SYSTEM=("You control @ and attack right. This is your first touch after winning it. A turnover can leave "
        "our goalkeeper exposed. Use a short pass when your aim and a clear lane already line up. If a "
        "challenger blocks that pass, a touch away from pressure or a loft upfield can buy time and territory. "
        "Choose one displayed button for the current tick."+MENU_SUFFIX)


def play(stage,mode,seeds,system,dest=OUT,estimate=None):
    fs=json.loads((LATEST/"features.json").read_text())
    if mode!="regular":
        fs["exposed_recovery"]=dict(system=system)
        if estimate is not None:
            fs["exposed_recovery"]["estimate"]=estimate
    stats=Counter()
    scores=[]
    for g in fixtures(dest/stage/mode,fs,seeds):
        scores.append(g["score"])
        losses,_=examine(g)
        stats.update(own_half_losses=len(losses),goals_after_loss=sum(e["goal"] for e in losses))
        rows=g["decisions"]
        for i,r in enumerate(rows):
            if first_touch(rows,i) is None:
                continue
            stats["chances"]+=1
            if mode!="regular":
                cue=messages(g,i)
                if cue is None:
                    continue
                stats["shown"]+=1
                assert r["reply"] in displayed_keys(cue[1]["content"],keys_for(*options(fs)))
                stats[r["action"]]+=1
    return dict(**score_totals(scores),recoveries=stats)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    stages=dict(development=list(range(14175,14195)),confirmation=list(range(14195,14235)))
    configs=dict(regular=None,field=SYSTEM)
    save(OUT/"design.json",dict(seeds=stages,source=str(LATEST),system=SYSTEM,method="Change only the first "
         "button on a live, pressured own-half recovery with at most one outfield teammate closer to our goal. "
         "Show cover, challenger direction, currently held aim, any clear passing lane, and space for a touch. "
         "Require wins and clean wins to hold or improve, no more goals conceded overall or on the opponent "
         "possession following an own-half loss, 90% scoring floor and strict improvement in clean wins or "
         "total goals against. Repeat on 40 new medium seeds before a fresh qualification."))
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs={m:pool.submit(play,stage,m,seeds,system) for m,system in configs.items()}
            a,b=jobs["field"].result(),jobs["regular"].result()
        passed=(a["recoveries"]["chances"]>0 and acceptable(a,b) and
                a["recoveries"]["goals_after_loss"]<=b["recoveries"]["goals_after_loss"])
        save(OUT/(stage+".json"),dict(field=a,regular=b,passed=passed))
        print(stage,a,b,passed,flush=True)
        if not passed:
            save(OUT/"decision.json",dict(stopped=stage))
            break
    else:
        folder,result=qualification(OUT/"confirmation/field","medium")
        audit(folder,LATEST,"paired-offside-player")
        save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
        if result["passed"] and twenty_clean_wins(result["scores"]):
            qualification(folder,"hard")
