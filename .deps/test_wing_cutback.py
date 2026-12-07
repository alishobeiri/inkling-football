"""Compare maintaining an attack with a cutback against the usual wide choices in full medium games."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from audit_own_half_losses import examine
from branch_runner_or_carrier import ROOT
from match_analysis import score_totals
from match_store import save
from replay_scoring_regains import LATEST
from sampling_protocol import MENU_SUFFIX
from test_restart_flight import fixtures,qualification,twenty_clean_wins
from wing_cutback import route

OUT=ROOT/"runs/tinker-imitation/concession-risk/wing-cutback"
SYSTEM=("Attack right. We lead. A square pass or cutback from the wing can keep the attack in their half "
        "and give a central teammate a better angle to shoot. If the lane closes or you have a cleaner shot, "
        "use another option. A movement button aims, p plays the ground pass. Choose one displayed button."+MENU_SUFFIX)


def deliveries(g):
    rows=g["decisions"]+[dict(state=g["final_state"])]
    events=[]
    last_end=-1
    for i in range(len(rows)-1):
        if i<=last_end:
            continue
        r=rows[i]
        if r["reply"]!="p":
            continue
        f=route(rows,i)
        if not f or not f["aligned"]:
            continue
        s=r["state"]
        result="unresolved"
        for j in range(i+1,min(i+51,len(rows))):
            z=rows[j]["state"]
            if z["score"]!=s["score"] or z["mode"]!="normal":
                result="stopped"
                break
            side,owner=z["possession"]
            if side==1 or side==0 and owner!=s["active"]:
                result="opponent" if side==1 else "named" if owner==f["target"] else "other_teammate"
                break
        else:
            j=min(i+50,len(rows)-1)
        last_end=j-1
        goal=False
        if result=="named":
            for k in range(j+1,min(j+101,len(rows))):
                u=rows[k]["state"]
                if u["score"]!=s["score"]:
                    goal=u["score"][0]>s["score"][0]
                    break
                if u["mode"]!="normal" or u["possession"][0]==1:
                    break
        events.append(dict(seed=g["seed"],tick=i,receipt=j,carrier=s["active"],target=f["target"],result=result,goal=goal))
    return events


def play(stage,mode,seeds):
    fs=json.loads((LATEST/"features.json").read_text())
    if mode=="cutback":
        fs["wing_cutback"]=dict(system=SYSTEM)
    result=Counter()
    scores=[]
    events=[]
    for g in fixtures(OUT/stage/mode,fs,seeds):
        scores.append(g["score"])
        lost,_=examine(g)
        result.update(own_half_losses=len(lost),goals_after_loss=sum(e["goal"] for e in lost))
        result["opportunities"]+=sum(route(g["decisions"],i) is not None for i in range(len(g["decisions"])))
        for e in deliveries(g):
            result.update(attempts=1,goals_after_completed_pass=e["goal"])
            result[e["result"]]+=1
            events.append(e)
    save(OUT/stage/mode/"cutback-events.json",events)
    return dict(**score_totals(scores),passing=result)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    stages=dict(development=list(range(14355,14375)),confirmation=list(range(14375,14415)))
    save(OUT/"design.json",dict(seeds=stages,source=str(LATEST),system=SYSTEM,method="On a lead, when the carrier "
         "is wide in the final third, show an onside square or backward receiver with a clear predicted short "
         "passing lane. Check whether actual kicks reach that player and whether our ensuing possession scores. "
         "Require confirmed completed passes, no loss of wins, clean wins or goals scored, no more goals against "
         "or goals after own-half losses, and strict improvement in goals scored, goals against, or clean wins."))
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs={m:pool.submit(play,stage,m,seeds) for m in ("regular","cutback")}
            a,b=jobs["cutback"].result(),jobs["regular"].result()
        passed=(a["passing"]["named"]>0 and a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"] and
                a["goals_for"]>=b["goals_for"] and a["goals_against"]<=b["goals_against"] and
                a["passing"]["goals_after_loss"]<=b["passing"]["goals_after_loss"] and
                (a["goals_for"]>b["goals_for"] or a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"]))
        save(OUT/(stage+".json"),dict(cutback=a,regular=b,passed=passed))
        print(stage,a,b,passed,flush=True)
        if not passed:
            save(OUT/"decision.json",dict(stopped=stage))
            break
    else:
        folder,result=qualification(OUT/"confirmation/cutback","medium")
        audit(folder,LATEST,"paired-offside-player")
        save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
        if result["passed"] and twenty_clean_wins(result["scores"]):
            qualification(folder,"hard")
