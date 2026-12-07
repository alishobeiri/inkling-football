"""Replay eligible outlet decisions in moves where a quick own-half giveaway led to a goal."""
from collections import defaultdict
from pathlib import Path
import json
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,CACHE
from compare_space_before_pass import engine
from evaluate_inkling import DecisionCache
from first_time_regain_outlet import choice
from match_store import load_match,save
from test_cover_behind_keeper import OUT as COVER,archives
from test_first_time_regain_outlet import OUT,MODES,player


def select():
    ps={int(p.stem[6:]):p for p in archives()}
    examples=json.loads((COVER/"turnover-contacts.json").read_text())["cases"]
    counts=defaultdict(int);result=[]
    for r in examples:
        if r["entry"]!="opponent" or r["continuous_ticks"]>5:
            continue
        p=ps[r["seed"]]
        t=r["last_own_possession"]-r["continuous_ticks"]+1
        ticks=[]
        if r["controlled_at_entry"]:
            rs=load_match(p)["decisions"]
            for i in range(t-8,t):
                s=rs[i]["state"]
                if (s["active"]==r["last_owner"] and not rs[i].get("target_comparison") and
                        choice(rs,i,rs[i]["reply"],"early")):
                    ticks.append(i)
        g=None
        if ticks:
            g=f"known-{counts[r['seed']]}";counts[r["seed"]]+=1
        result.append(dict(seed=r["seed"],regain=t,goal=r["goal"],controlled=r["controlled_at_entry"],path=str(p),
                           tick=ticks[0] if ticks else None,group=g))
    return result


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    design=select();frozen_json(OUT/"known-selections.json",design)
    groups=sorted({r["group"] for r in design if r["group"]})
    cache=DecisionCache(CACHE,"",(Path(design[0]["path"]).parent/"sampler-checkpoint.txt").read_text().strip())
    try:
        cases=[]
        for group in groups:
            paths=[Path(r["path"]) for r in design if r["group"]==group]
            cases.extend(collect(paths,group,cache,OUT,__file__))
    finally:
        cache.db.close()
    totals={}
    for m in MODES:
        arms=[r["arms"][m] for r in cases]
        totals[m]=dict(changed_opening=sum(a["buttons"][0]!=r["arms"]["usual"]["buttons"][0] for a,r in zip(arms,cases)),
                       scored=sum(a["goals"][0] for a in arms),conceded=sum(a["goals"][1] for a in arms),
                       conceded_15s=sum(a["goals_15s"][1] for a in arms))
    result=dict(original_goals=len(design),controlled=sum(r["controlled"] for r in design),eligible=len(cases),totals=totals)
    save(OUT/"known-results.json",result);print(result,flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        path=Path(sys.argv[2]);group=sys.argv[3]
        t,=[r["tick"] for r in json.loads((OUT/"known-selections.json").read_text()) if r["group"]==group and r["path"]==str(path)]
        engine(path,group,sample_event=lambda rows,seed:t,output=OUT,modes=MODES,policy=player,
               phase_tag="regain_outlet_timing",delayed_modes=("late",),control_metrics=True,defensive_metrics=True)
    else:
        main()
