"""Compare the native pass-duration context with the incumbent on identical medium games."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from audit_own_half_losses import examine
from calibrate_defensive_pass_power import OUT as SRC
from match_analysis import score_totals
from match_store import save
from pass_gauge import read
from replay_scoring_regains import LATEST
from sampling_protocol import MENU_SUFFIX
from test_archived_tactics_together import acceptable
from test_restart_flight import fixtures,qualification,twenty_clean_wins

OUT=SRC/"full-matches"
SYSTEM=("You control @. The pass button is already down. Choose the duration that gives a teammate space "
        "to receive in our half. Releasing the pass button keeps the current direction. Use one listed key."+MENU_SUFFIX)


def play(stage,mode,seeds,params):
    fs=json.loads((LATEST/"features.json").read_text())
    if mode=="gauge":
        fs["pass_gauge"]=dict(system=SYSTEM,params=params)
    scores=[]
    c=Counter()
    for g in fixtures(OUT/stage/mode,fs,seeds):
        scores.append(g["score"])
        lost,_=examine(g)
        c.update(own_half_losses=len(lost),scoring_giveaways=sum(e["goal"] for e in lost))
        rows=g["decisions"]+[dict(state=g["final_state"])]
        last=-1
        for i,r in enumerate(rows[:-1]):
            f=read(rows,i,params)
            if not f:
                continue
            c.update(chances=1,uncharged=r["reply"]=="5",charged=r["reply"]==f["key"])
            expected="5" if f["release"]["safe"] else f["key"]
            c["chose_open"]+=int(r["reply"]==expected)
            if last==f["start"]:
                continue
            last=f["start"]
            c["passes"]+=1
            n=r["state"]["active"]
            for row in rows[i+1:i+51]:
                s=row["state"]
                if s["mode"]!="normal" or s["score"]!=r["state"]["score"]:
                    break
                side,who=s["possession"]
                if side==1 or side==0 and who!=n:
                    c.update(received=side==0,intercepted=side==1)
                    break
    return dict(**score_totals(scores),passing=c)


if __name__=="__main__":
    v=json.loads((SRC/"results.json").read_text())
    assert v["passed"]
    params=v["params"]
    OUT.mkdir(exist_ok=True)
    stages=dict(development=list(range(14715,14735)),confirmation=list(range(14735,14775)))
    save(OUT/"design.json",dict(seeds=stages,params=params,system=SYSTEM,method="Offer a pass-duration choice "
         "when maintaining the button for one more tick changes the estimated receiver and only one outlet is "
         "onside, has at least 3.2 m room and a 2 m lane. Both options retain the held direction. Track exact "
         "actions, actual receptions, own-half giveaways leading to goals and all match results. Require "
         "equal or better wins and clean wins, no more goals conceded or scoring giveaways, at least 90% "
         "of goals scored, and either more clean wins or fewer conceded. Retest on 40 seeds before qualification."))
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs={m:pool.submit(play,stage,m,seeds,params) for m in ("gauge","regular")}
            a,b=jobs["gauge"].result(),jobs["regular"].result()
        passed=(a["passing"]["chose_open"]>0 and acceptable(a,b)
                and a["passing"]["scoring_giveaways"]<=b["passing"]["scoring_giveaways"])
        save(OUT/(stage+".json"),dict(gauge=a,regular=b,passed=passed))
        print(stage,a,b,passed,flush=True)
        if not passed:
            save(OUT/"decision.json",dict(stopped=stage))
            break
    else:
        folder,result=qualification(OUT/"confirmation/gauge","medium")
        audit(folder,LATEST,"paired-offside-player")
        save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
        if result["passed"] and twenty_clean_wins(result["scores"]):
            qualification(folder,"hard")
