"""Test a defensive read during the flight from an own-half release."""
from collections import Counter
from pathlib import Path
import sys

from audit_pre_receipt_motion import groups
from branch_return_run import collect
from coach_defensive_examples import wait_for
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from learn_loose_ball_after_recovery import OUT
from loose_ball_after_recovery import SYSTEM, offer
from match_store import save
from play_crowded_warning import read
import probe_incoming_receiver_policy as reactive


def main():
    wait_for(OUT/"forecast.json")
    if not read(OUT/"forecast.json")["eligible"]:
        save(OUT/"replay-results.json",dict(advanced=False,reason="Forecast did not qualify."))
        return
    fixtures=groups()
    p=fixtures["screen"][0].parent
    cache=DecisionCache(CACHE,"",(p/"sampler-checkpoint.txt").read_text().strip())
    specialists=read(p/"features.json")["passing_target_comparison"]
    for name in ("hard_defense_rl","receipt_outlet"):
        if sampler:=specialists.get(name,{}).get("sampler"):
            key=specialists[name+"_system"]
            cache.specialists[key]=DecisionCache(CACHE,key,sampler)
    try:
        reports={}
        for stage in ("screen","second"):
            rs=collect(fixtures[stage],stage,cache,OUT,__file__)
            arms={}
            for arm in ("current","read"):
                c=Counter()
                for r in rs:
                    z=r["arms"][arm]
                    c.update({k:z[k] for k in ("gf","ga","box","regained")})
                    c["ours_within_three_seconds"]+=z["regain_tick"] is not None and z["regain_tick"]<=30
                arms[arm]=c
            a,b=arms.values()
            changed=sum(r["chosen"]!=r["tag"]["original"] for r in rs)
            reports[stage]=dict(n=len(rs),changed=changed,arms=arms,
                passed=changed>=5 and b["ga"]<=a["ga"] and b["gf"]-b["ga"]>=a["gf"]-a["ga"])
            save(OUT/(stage+"-replays.json"),reports[stage])
            print(stage,reports[stage],flush=True)
        ga=sum(s["arms"]["read"]["ga"]-s["arms"]["current"]["ga"] for s in reports.values())
        gf=sum(s["arms"]["read"]["gf"]-s["arms"]["current"]["gf"] for s in reports.values())
        save(OUT/"replay-results.json", dict(groups=reports,advanced=all(s["passed"] for s in reports.values()) and (ga<0 or ga==0 and gf>0)))
    finally:
        cache.db.close()
        for c in cache.specialists.values():
            c.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        reactive.HORIZON=200
        reactive.engine(Path(sys.argv[2]),sys.argv[3],OUT,SYSTEM,offer,model_path=OUT/"model.json",
                        before_first_concession=False,observe_counter=True)
    else:
        main()
