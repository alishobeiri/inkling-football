"""Test holding the pass direction for an open forward outlet in real medium matches."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from audit_own_half_losses import examine
from match_analysis import score_totals
from match_store import save
from outlet_windup import messages,pending
from replay_scoring_regains import LATEST
from replay_windup_aim import OUT as PROJECT,pass_outcome
from sampling_protocol import MENU_SUFFIX
from test_archived_tactics_together import acceptable
from test_restart_flight import fixtures,qualification,twenty_clean_wins

OUT=PROJECT/"open-forward-outlet"
SYSTEM=("We attack right. You have already started a pass in our half. Keep aiming at the open teammate "
        "through contact while the forward lane stays clear. Choose one displayed button."+MENU_SUFFIX)


def play(stage,mode,seeds,dest=OUT,directions=False):
    features=json.loads((LATEST/"features.json").read_text())
    cfg=dict(system=SYSTEM)
    if directions:
        cfg["directions_only"]=True
    if mode=="hold":
        features["outlet_windup"]=cfg
    scores=[]
    counts=Counter()
    examples=[]
    for g in fixtures(dest/stage/mode,features,seeds):
        scores.append(g["score"])
        lost,_=examine(g)
        counts.update(own_half_losses=len(lost),scoring_losses=sum(r["goal"] for r in lost))
        seen=set()
        rows=g["decisions"]+[dict(state=g["final_state"])]
        study=dict(g,features=dict(features,outlet_windup=cfg))
        for i,r in enumerate(rows[:-1]):
            f=pending(rows,i)
            if not f or (directions and messages(study,i) is None):
                continue
            counts.update(opportunities=1,held=r["reply"]==f["aim"])
            request=i-f["age"]
            if request in seen:
                continue
            seen.add(request)
            o=pass_outcome([q["state"] for q in rows[request:request+151]],dict(
                shirt=r["state"]["active"],target=f["target"]))
            counts.update(attempts=1,completed=o["teammate"],named=o["named"],intercepted=o["intercepted"])
            examples.append(dict(seed=g["seed"],tick=request,carrier=r["state"]["active"],target=f["target"],
                                 named=o["named"],received=o["teammate"],intercepted=o["intercepted"]))
    save(dest/stage/mode/"passes.json",examples)
    return dict(**score_totals(scores),passing=counts)


if __name__=="__main__":
    import sys
    directions=sys.argv[1:]==["--directions-only"]
    dest=OUT/"direction-decisions" if directions else OUT
    dest.mkdir(exist_ok=True)
    first=14655 if directions else 14595
    stages=dict(development=list(range(first,first+20)),confirmation=list(range(first+20,first+60)))
    save(dest/"design.json",dict(seeds=stages,system=SYSTEM,original_direction_menu_only=directions,method="While an own-half pass is still winding "
         "up, the estimated receiver must be ahead of the carrier, onside, and open both when the kick was "
         "requested and now. Require 3.2 m around the receiver and a 2 m passing lane for opponents' current "
         "and projected positions. The hosted model may continue the original aim or pick another available "
         "action. The kick and first decision on recovery belong to the original player. Require nonworsening "
         "win count, clean wins, concessions and scoring giveaways; at least 90% of original goals and an "
         "improvement in clean wins or concessions. Repeat on an independent set before qualification."))
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs={m:pool.submit(play,stage,m,seeds,dest,directions) for m in ("hold","regular")}
            a,b=jobs["hold"].result(),jobs["regular"].result()
        passed=a["passing"]["held"]>0 and acceptable(a,b) and a["passing"]["scoring_losses"]<=b["passing"]["scoring_losses"]
        save(dest/(stage+".json"),dict(hold=a,regular=b,passed=passed))
        print(stage,a,b,passed,flush=True)
        if not passed:
            save(dest/"decision.json",dict(stopped=stage))
            break
    else:
        folder,result=qualification(dest/"confirmation/hold","medium")
        audit(folder,LATEST,"paired-offside-player")
        save(dest/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
        if result["passed"] and twenty_clean_wins(result["scores"]):
            qualification(folder,"hard")
