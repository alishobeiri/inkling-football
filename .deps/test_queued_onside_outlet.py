"""Compare beginning the short pass immediately and steering it as the button is released."""
from collections import Counter
from pathlib import Path
import json
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT
from evaluate_inkling import DecisionCache
from match_store import save
from player_context import KEY_TO_ACTION
from probe_moving_short_target import engine
from progressive_onside_outlet import SYSTEM, keep_pass_aim, tap_offer
from test_progressive_onside_outlet import OUT as PARENT, paths, plan

OUT=PARENT/"tap-before-turning"


def first(rows,i,key,event,ask):
    value=tap_offer(rows,i,key)
    assert value and all(event[k]==v for k,v in value.items())
    return ask(SYSTEM,value["text"])


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="The controlled native delivery comparison suggested that tapping before turning can release the pass before pressure arrives. Offer that choice to hosted Inkling, then offer the target heading on button release and during the wind-up if it remains onside. The through ball remains available. Make the same decision on all the earlier cases including successful long passes. Assess separately on the two other medium cohorts. Require fewer offsides, more named receptions, at least as many controlled ticks and goals for and no more concessions on both held-out cohorts pooled, followed by fresh full games."))
    es=plan(stage);seeds={e["seed"] for e in es};ps=[p for p in paths(stage) if int(p.stem[6:]) in seeds]
    events=[]
    from match_store import load_match
    for p in ps:
        g=load_match(p)
        for e in es:
            if e["seed"]==g["seed"]:
                f=tap_offer(g["decisions"],e["tick"],"l");events.append(dict(seed=g["seed"],tick=e["tick"],**f))
    frozen_json(OUT/(stage+"-positions.json"),events)
    db=DecisionCache(CACHE,"",(ps[0].parent/"sampler-checkpoint.txt").read_text().strip())
    try:rs=collect(ps,stage,db,OUT,__file__)
    finally:db.db.close()
    assert len(rs)==len(es)
    result={}
    for m in ("usual","tap"):
        c=Counter()
        for r in rs:
            e=r["event"];a=r["outcomes"][m]
            c[a["first"][0]]+=1;c["named"]+=a["first"][0]=="completed" and e["outlet"]["shirt"]==a["first"][2]
            c["changed"]+=a["buttons"][0]!="l"
            for k in ("gf","ga","owned_ticks"):c[k]+=a[k]
        result[m]=c
    save(OUT/(stage+".json"),dict(positions=len(rs),counts=result,events=rs))
    print(stage,len(rs),result,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="--engine":
        engine(Path(sys.argv[2]),sys.argv[3],opening=first,follow=keep_pass_aim,output=OUT,variant="tap")
    else:
        for stage in sys.argv[1:]:run(stage)
