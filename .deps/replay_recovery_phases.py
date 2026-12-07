"""Separate the effect of changing the ball winner's decisions from changing the receiver's."""
from collections import Counter
from pathlib import Path
import sys

from branch_runner_or_carrier import CACHE, PARENT
from branch_return_run import collect
from central_regain import regain
from evaluate_inkling import DecisionCache
from match_store import save
from replay_own_half_recovery import SPAN, engine
from replay_ranked_recoveries import consequence
from test_archived_tactics_together import OUT as LEAGUE
from test_central_regain import OUT as CENTRAL
from fit_recovery_sequence import OUT as TRAINED

OUT=TRAINED/"carrier-or-receiver"
MODES=("usual","carrier_only","after_release")


def points(g):
    rows=g["decisions"]
    records={}
    last=-SPAN
    for i in range(1,len(rows)-SPAN):
        if i-last>=SPAN and regain(rows,i):
            records[i]=dict(shirt=rows[i]["state"]["active"])
            last=i
    return records


def scoring_loss(states):
    metric=consequence(states)
    first=states[0]
    loss=False
    goal=False
    for s in states[1:]:
        if s["score"]!=first["score"]:
            goal=loss and s["score"][1]>first["score"][1]
            break
        if s["mode"]!="normal":
            break
        side,n=s["possession"]
        if loss and side==0 and not (n==0 and s["ball"][0]<-1):
            break
        if side==1:
            loss=True
        if not loss and side==0 and s["ball"][0]>=0:
            break
    return dict(**metric,goal_after_giveaway=goal)


def acceptable(a,b):
    return (a["altered"]>0 and a["goal_after_giveaway"]<=b["goal_after_giveaway"] and
            a["ga"]<=b["ga"] and a["gf"]>=.9*b["gf"] and a["early_giveaway"]<=b["early_giveaway"]
            and (a["ga"]<b["ga"] or a["goal_after_giveaway"]<b["goal_after_giveaway"]))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],study="phase_sequence")
    else:
        OUT.mkdir(exist_ok=True)
        stages=dict(development=sorted((CENTRAL/"development/regular").glob("match-*.json")),
                    confirmation=sorted((LEAGUE/"confirmation/regular").glob("match-*.json")))
        save(OUT/"design.json",dict(seeds={s:[p.stem for p in v] for s,v in stages.items()},
             method="Same native state and actual hosted Inkling in each arm. Apply the recovery sequence "
             "only while the original player continuously owns the ball, or only after it leaves that player. "
             "The other phase uses the original policy. Track actual changes, open-play goals directly after "
             "a turnover, box entries, quick giveaways, controlled exits and all 15-second scoring. "
             "Require improvement in actual goals against, or goals following a giveaway, without worsening "
             "either, with no more quick giveaways and at least 90 percent of baseline scoring. Select once "
             "on 16 fixtures, then confirm on 40 different fixtures."))
        cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
        eligible=list(MODES[1:])
        try:
            for stage,files in stages.items():
                cases=collect(files,stage,cache,OUT,__file__)
                totals={m:Counter() for m in MODES}
                for r in cases:
                    for m,o in r["outcomes"].items():
                        totals[m].update(cases=1,**{k:o[k] for k in ("goal_after_giveaway",
                                    "box_after_loss","early_giveaway","exit","ga","gf","altered")})
                eligible=[m for m in eligible if acceptable(totals[m],totals["usual"])]
                if len(eligible)>1:
                    eligible=[min(eligible,key=lambda m:(totals[m]["ga"],totals[m]["goal_after_giveaway"],
                                                         -totals[m]["gf"],totals[m]["early_giveaway"]))]
                save(OUT/(stage+".json"),dict(totals=totals,eligible=eligible))
                print(stage,totals,eligible,flush=True)
                if not eligible:
                    break
            save(OUT/"decision.json",dict(stage=stage,eligible=eligible))
        finally:
            cache.db.close()
