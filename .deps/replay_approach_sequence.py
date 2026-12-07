"""Compare expert timing before an imminent challenge with waiting for the first recorded touch."""
from collections import Counter
from math import dist
from pathlib import Path
import sys

from branch_runner_or_carrier import CACHE, PARENT
from branch_return_run import collect
from evaluate_inkling import DecisionCache
from inspect_reference_regains import OUT as REFERENCE
from match_store import save
from own_half_recovery import approach
from player_context import ACTION_KEYS
from replay_own_half_recovery import SPAN, engine
from tactical_context import xy
from test_archived_tactics_together import OUT as LEAGUE

OUT=REFERENCE/"before-the-recovery"
MODES=("usual","on_control","before_control")


def candidates(g):
    rows=g["decisions"]
    points={}
    previous=-SPAN
    for i in range(8,len(rows)-SPAN):
        if i-previous<SPAN or not (f:=approach(rows,i)):
            continue
        if any(r["reply"] not in ACTION_KEYS for r in rows[i-8:i]):
            continue
        previous=i
        points[i]=f
    return points


def next_button(mode,states,f,window,reserved,predict):
    h=len(states)-1
    s=states[-1]
    if s["mode"]!="normal" or s["score"]!=states[0]["score"] or any(k is None for _,k in window):
        return None,None,True
    gained=next((j for j,z in enumerate(states) if z["possession"][0]==0),None)
    if gained is None:
        if h>=12 or s["active"]!=f["shirt"] or dist(xy(s["ours"][s["active"]]),xy(s["ball"]))*54.4>6:
            return None,None,True
        if mode=="on_control":
            return None,None,False
    else:
        if s["possession"][0]==1 or h-gained>=25:
            return None,None,True
        owner=states[gained]["possession"][1]
        received=next((j for j in range(gained+1,len(states)) if states[j]["possession"][0]==0
                       and states[j]["possession"][1]!=owner),None)
        if received is not None and (h-received>=3 or s["active"]!=states[received]["possession"][1]):
            return None,None,True
    if reserved is not None and reserved[0]==s["active"]:
        return reserved[1],None,False
    rank=predict(window)
    k=rank["next_key"]
    return rank["key"], (s["active"],k) if k is not None else None,False


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],study="approach_sequence")
    else:
        OUT.mkdir(exist_ok=True)
        stages={s:sorted((LEAGUE/s/"regular").glob("match-*.json"))[:n]
                for s,n in (("development",12),("confirmation",24))}
        save(OUT/"design.json",dict(seeds={s:[p.stem for p in ps] for s,ps in stages.items()},method=
             "At the first currently observable challenge in each nonoverlapping 15-second window, try the "
             "offline reference through the receiver's first three touches. Start either before the challenge "
             "or once our team actually gains possession. Stop after 1.2 seconds without winning the ball. "
             "Return to the same hosted Inkling player on all later ticks. Require more recoveries still "
             "held at three seconds, as many controlled exits, no extra goals conceded and at least 90% of "
             "baseline scoring on both stages. Also compare the two intervention timings directly."))
        cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
        eligible=list(MODES[1:])
        try:
            for stage,files in stages.items():
                records=collect(files,stage,cache,OUT,__file__)
                totals={m:Counter() for m in MODES}
                for r in records:
                    for m,v in r["outcomes"].items():
                        totals[m].update(cases=1,**v)
                b=totals["usual"]
                eligible=[m for m in eligible if (a:=totals[m])["kept_three"]>b["kept_three"]
                          and a["controlled_exit"]>=b["controlled_exit"] and a["ga"]<=b["ga"]
                          and a["gf"]>=.9*b["gf"]]
                save(OUT/(stage+".json"),dict(totals=totals,eligible=eligible))
                print(stage,totals,eligible,flush=True)
                if not eligible:
                    break
            save(OUT/"decision.json",dict(stage=stage,eligible=eligible))
        finally:
            cache.db.close()
