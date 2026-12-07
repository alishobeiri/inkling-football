"""Measure what changes if the reference's first button or two-button plan is taken after the regain."""
from collections import Counter
import json
from pathlib import Path
import sys

from branch_runner_or_carrier import CACHE,PARENT
from branch_return_run import collect
from evaluate_inkling import DecisionCache
from inspect_reference_regains import OUT as PROJECT
from match_store import save
from passing_targets import receiver_on_heading,receivers
from replay_first_time_outlet import buffer_outcome
from replay_own_half_recovery import SPAN,engine
from replay_pressured_kicks import kick_outcome
from test_central_regain import OUT as CENTRAL,BASE
from test_regain_distribution import read

OUT=PROJECT/"two-buttons"
MODES=("usual","button","plan")


def reference_points(g,stage):
    rows=g["decisions"]
    records=read(PROJECT/stage/f'match-{g["seed"]}.json')["records"]
    found={}
    last=-SPAN
    for e in records:
        i=e["tick"]
        if i-last<SPAN:
            continue
        z=rows[i]["state"]
        plan=e["top"][0]
        target=None
        if plan["next_key"] and plan["key"] in ("p","h","l"):
            x,y,players=receivers(z,rows[i-1]["state"])
            target=receiver_on_heading(x,y,players,plan["next_key"],{"p":.16,"h":.42,"l":.31}[plan["key"]])[0]
        found[i]=dict(shirt=z["active"],target=target,key=plan["key"],follow=plan["next_key"],
                      usual=rows[i]["reply"],margin=round(plan["score"]-e["top"][1]["score"],2))
        last=i
    return found


def opening_button(mode,h,states,f):
    if h==0:
        return f["key"]
    s=states[-1]
    if (mode=="plan" and h==1 and f["follow"] and s["active"]==f["shirt"] and s["score"]==states[0]["score"]
            and s["mode"]=="normal" and s["possession"][0]!=1):
        return f["follow"]


def reference_outcome(states,f):
    return dict(**kick_outcome(states),**buffer_outcome(states,f))


def run():
    OUT.mkdir(exist_ok=True)
    stages=dict(development=sorted((CENTRAL/"development/regular").glob("match-*.json")),
                confirmation=sorted(BASE.glob("match-*.json")))
    save(OUT/"design.json",dict(seeds={k:[p.stem for p in v] for k,v in stages.items()},method=(
        "On nonoverlapping central own-half regains compare Inkling's recorded action, the offline reference's "
        "first native button, and its complete kick-and-aim pair when a follow-up exists and the same defender "
        "is still controlled. Resume Inkling immediately. Record uninterrupted possession, controlled exits, "
        "losses within three seconds, and fifteen-second scoring from the same native game snapshot. Advance "
        "if quick giveaways fall, exits and goals against hold or improve, and goals for are at least 90%.")))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    eligible=list(MODES[1:])
    try:
        for stage,paths in stages.items():
            read(PROJECT/(stage+"-choices.json"))
            cs=collect(paths,stage,cache,OUT,__file__)
            totals={m:Counter() for m in MODES}
            for r in cs:
                for m,o in r["outcomes"].items():
                    totals[m].update(cases=1,**{k:o[k] for k in (
                        "early_giveaway","exit","kept_three","kept_five","teammate","opponent","gf","ga")})
            b=totals["usual"]
            eligible=[m for m in eligible if (a:=totals[m])["early_giveaway"]<b["early_giveaway"] and
                      a["exit"]>=b["exit"] and a["ga"]<=b["ga"] and a["gf"]>=.9*b["gf"]]
            save(OUT/(stage+".json"),dict(totals=totals,eligible=eligible))
            print(stage,totals,eligible,flush=True)
            if not eligible:
                break
        save(OUT/"decision.json",dict(stage=stage,eligible=eligible))
    finally:
        cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],study="reference")
    else:
        run()
