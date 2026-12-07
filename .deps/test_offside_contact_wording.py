"""Test whether Inkling acts on the offside forecast when it is described at ball contact."""
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from branch_runner_or_carrier import CACHE
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from moving_offside import briefing
from player_context import messages_at
from replay_scoring_regains import LATEST
from sampling_protocol import MENU_SUFFIX
from test_archived_tactics_together import acceptable
from test_moving_offside import OUT as SOURCE,play
from test_restart_flight import qualification,twenty_clean_wins

OUT=SOURCE/"contact-first"
SYSTEM=("We attack right. Offside is judged at the kick. Carry through the open lane if the runner "
        "will be beyond both the ball and defensive line at contact. Reassess on your next touch. "
        "Choose one listed button."+MENU_SUFFIX)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    report=json.loads((SOURCE/"release-calibration.json").read_text())
    assert report["passed"]
    cfg=dict(report["config"],system=SYSTEM,maximum_now=1,contact_first=True)
    stages=dict(development=list(range(14535,14555)),confirmation=list(range(14555,14595)))
    save(OUT/"design.json",dict(config=cfg,seeds=stages,method="In the previous 20 fixtures the ambiguous "
         "current-versus-future wording produced nine passes and zero carries. Test the revised contact-first "
         "wording on those same actual decisions before starting new fixtures. Allow the new cue while the "
         "current margin is at most 1 m beyond the line, where the incumbent's existing warning has not fired. "
         "Require actual carries, nonregressing wins, clean wins and concessions and at least 90% scoring, "
         "with a strict defensive improvement and no additional scoring own-half giveaways."))
    cache=DecisionCache(CACHE,"",(LATEST/"sampler-checkpoint.txt").read_text().strip())
    records=[]
    try:
        for p in sorted((SOURCE/"development/forecast").glob("match-*.json")):
            g=load_match(p)
            other=dict(g,features=dict(g["features"],moving_offside=cfg))
            for i,r in enumerate(g["decisions"]):
                if messages_at(g,i)[0]["content"]!=report["config"]["system"]:
                    continue
                pair,f=briefing(other,i)
                reply=cache.choose(pair[1]["content"],pair[0]["content"])
                records.append(dict(seed=g["seed"],i=i,old=r["reply"],new=reply,carry=f["carry"]))
    finally:
        cache.db.close()
    carries=sum(r["new"]==r["carry"] for r in records)
    save(OUT/"same-state.json",dict(decisions=records,carries=carries))
    print("same states",len(records),carries,flush=True)
    if not carries:
        save(OUT/"decision.json",dict(stopped="unchanged choices"))
    else:
        for stage,seeds in stages.items():
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs={m:pool.submit(play,stage,m,seeds,cfg,OUT) for m in ("regular","forecast")}
                a,b=jobs["forecast"].result(),jobs["regular"].result()
            passed=(a["passing"]["carried"]>0 and acceptable(a,b) and a["passing"]["goals_after_loss"]<=b["passing"]["goals_after_loss"])
            save(OUT/(stage+".json"),dict(forecast=a,regular=b,passed=passed))
            print(stage,a,b,passed,flush=True)
            if not passed:
                save(OUT/"decision.json",dict(stopped=stage))
                break
        else:
            folder,result=qualification(OUT/"confirmation/forecast","medium")
            audit(folder,LATEST,"paired-offside-player")
            save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
            if result["passed"] and twenty_clean_wins(result["scores"]):
                qualification(folder,"hard")
