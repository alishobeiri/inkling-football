"""Locate when the full hosted recovery policy changes the cost of conceding possession."""
from collections import Counter
from pathlib import Path
import sys

from branch_runner_or_carrier import CACHE, PARENT
from branch_return_run import collect
from evaluate_inkling import DecisionCache
from fit_recovery_sequence import OUT as TRAINED
from match_store import save
from replay_own_half_recovery import engine
from replay_pressured_kicks import kick_outcome
from test_central_regain import BASE, OUT as CENTRAL

OUT=TRAINED/"paired-situations"
MODES=("usual","ranked")


def consequence(states):
    first=states[0]
    end=next((i for i,s in enumerate(states) if s["score"]!=first["score"] or s["mode"]!="normal"),len(states))
    loss=next((i for i,s in enumerate(states[:end]) if s["possession"][0]==1),None)
    box=False
    if loss is not None:
        for s in states[loss:end]:
            if s["possession"][0]==0:
                break
            if s["possession"][0]==1 and s["ball"][0]*54.4<=-37.9 and abs(s["ball"][1])*83.6<=20.16:
                box=True
                break
    return dict(**kick_outcome(states),box_after_loss=box)


def group_scores(records, selected=None):
    totals={}
    for r in records:
        for k,on in r["facts"]["situations"].items():
            if not on or selected and k!=selected:
                continue
            group=totals.setdefault(k,{m:Counter() for m in MODES})
            for m in MODES:
                v=r["outcomes"][m]
                group[m].update(cases=1,**{k:v[k] for k in ("early_giveaway","exit","box_after_loss","ga","gf")})
    return totals


def improved(group):
    a,b=group["ranked"],group["usual"]
    return (b["cases"]>=25 and a["ga"]<=b["ga"] and a["box_after_loss"]<=b["box_after_loss"] and
            a["gf"]>=.9*b["gf"] and a["early_giveaway"]<b["early_giveaway"] and
            (a["ga"]<b["ga"] or a["box_after_loss"]<b["box_after_loss"]))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],study="hosted_sequence")
    else:
        OUT.mkdir(exist_ok=True)
        sets=dict(development=sorted((CENTRAL/"development/regular").glob("match-*.json")),
                  confirmation=sorted(BASE.glob("match-*.json")))
        save(OUT/"design.json",dict(seeds={s:[p.stem for p in paths] for s,paths in sets.items()},
             method="At the exact same previously observed recovery compare the original hosted player with "
             "the new hosted recovery prompt. Return to the original at the end of this recovery. Count "
             "controlled exits, immediate giveaways, box entries on the immediately ensuing opposing possession "
             "and whole 15-second goals scored/conceded. Predefined start-state tests are the defensive third, "
             "near box, two or fewer teammates central and goal-side, retreating ball, backwards aim, and "
             "central ten metres. Choose the situation with the greatest concessions reduction per incident, "
             "then reductions in box entries and quick giveaways; require at least 25 examples and 90% scoring. "
             "Check the frozen choice on separate native states before trying it in full matches."))
        cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
        chosen=None
        try:
            for stage,paths in sets.items():
                records=collect(paths,stage,cache,OUT,__file__)
                groups=group_scores(records,chosen)
                if stage=="development":
                    eligible=[k for k,g in groups.items() if improved(g)]
                    def benefit(k):
                        g=groups[k]
                        return tuple((g["usual"][x]-g["ranked"][x])/g["usual"]["cases"] for x in
                                     ("ga","box_after_loss","early_giveaway"))
                    chosen=max(eligible,key=benefit) if eligible else None
                passed=bool(chosen and improved(groups[chosen]))
                save(OUT/(stage+".json"),dict(totals=groups,chosen=chosen,passed=passed))
                print(stage,chosen,groups.get(chosen),passed,flush=True)
                if not passed:
                    break
            save(OUT/"decision.json",dict(stage=stage,chosen=chosen,passed=passed))
        finally:
            cache.db.close()
