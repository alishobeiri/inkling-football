"""Test Inkling keeping the short pass aimed at the onside forward option through foot contact."""
from collections import Counter
from pathlib import Path
import json
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT
from evaluate_inkling import DecisionCache
from match_store import save
from probe_moving_short_target import engine
from progressive_onside_outlet import keep_pass_aim
from test_progressive_onside_outlet import OUT as PARENT, first, paths, plan

OUT = PARENT / "keep-aim-through-contact"


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Use the same initial progressive-outlet menu. Where Inkling opts to pass, ask for one short-pass tap after the turn and keep the aim onside until possession changes, the runner approaches offside, or eight ticks elapse. Every button is still chosen by the same hosted Inkling checkpoint. Freeze the prompt now. Measure the two development cohorts and two additional, seed-disjoint medium groups. Count all eligible sequences. Compare goals within 13s, controlled time before turnover, actual first offside, completions and the shirt receiving. A full-game test requires more named receptions, fewer pooled offsides, no lost goals for, no increased concessions and no decline in total controlled time on the additional groups pooled."))
    es=plan(stage)
    frozen_json(OUT/(stage+"-positions.json"),es)
    seeds={e["seed"] for e in es}
    ps=[p for p in paths(stage) if int(p.stem[6:]) in seeds]
    db=DecisionCache(CACHE,"",(ps[0].parent/"sampler-checkpoint.txt").read_text().strip())
    try:rs=collect(ps,stage,db,OUT,__file__)
    finally:db.db.close()
    assert len(rs)==len(es)
    cs={}
    for m in ("usual","keep"):
        c=Counter()
        for r in rs:
            e=r["event"];a=r["outcomes"][m]
            c[a["first"][0]]+=1;c["named"]+=a["first"][0]=="completed" and a["first"][2]==e["outlet"]["shirt"]
            c["changed"]+=a["buttons"][0]!="l"
            for k in ("gf","ga","owned_ticks"):c[k]+=a[k]
        cs[m]=c
    save(OUT/(stage+".json"),dict(positions=len(rs),counts=cs,events=rs))
    print(stage,len(rs),cs,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="--engine":
        engine(Path(sys.argv[2]),sys.argv[3],opening=first,follow=keep_pass_aim,output=OUT,variant="keep")
    else:
        for stage in sys.argv[1:]:
            run(stage)
