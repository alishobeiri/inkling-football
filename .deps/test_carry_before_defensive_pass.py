"""Offer a few touches to widen the angle after controlling a ball while facing back."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from compare_first_touch_exits import PATH as FOCAL
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from probe_moving_short_target import engine
from render_ground_outlet_shape import OUT as PARENT
from trace_native_concessions import source

OUT=PARENT/"carry-before-passing"
from wide_first_touch import offer, opening, follow


def files(stage):
    return [FOCAL] if stage=="focal" else sorted(source(stage).glob("match-*.json"))


def scan(path):
    g=load_match(path);rs=g["decisions"]
    return [dict(tick=i,seed=g["seed"],**q) for i,r in enumerate(rs[:-130]) if (q:=offer(rs,i,r["reply"]))]


def plan(stage):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="After a fresh own-half control, offer a wide carry if the original action is a lob, the player's visible movement is toward our own goal, and the near-side route is clear over five projected ticks. Review on each tick for up to half a second, allowing Inkling to choose the normal action or continue carrying as long as the lane is clear. Measure both teams' goals and verified opposing shots in the next 13 seconds on two disjoint 20-match cohorts. Keep the single diagnosed play separate. Advance if independent replays yield fewer shots or goals against while preserving goals for, with at least ten changed decisions total."))
    f=OUT/(stage+"-positions.json")
    if not f.exists():
        with ProcessPoolExecutor(max_workers=3) as pool:es=[e for group in pool.map(scan,files(stage)) for e in group]
        if stage=="focal":es=[e for e in es if e["tick"]==518]
        save(f,es)
    return json.loads(f.read_text())


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");es=plan(stage);seeds={e["seed"] for e in es}
    ps=[p for p in files(stage) if int(p.stem[6:]) in seeds]
    records=[]
    if ps:
        db=DecisionCache(CACHE,"",(ps[0].parent/"sampler-checkpoint.txt").read_text().strip())
        try:records=collect(ps,stage,db,OUT,__file__)
        finally:db.db.close()
    assert len(records)==len(es)
    counts={}
    for m in ("usual","carry"):
        c=Counter()
        for r in records:
            a=r["outcomes"][m];c.update(goals_for=a["gf"],goals_against=a["ga"],shots_against=len(a["shots"]),
                changed=a["buttons"][0]!=r["event"]["key"],completed=a["first"][0]=="completed",
                controlled_ticks=a["owned_ticks"])
        counts[m]=c
    save(OUT/(stage+".json"),dict(cases=len(es),counts=counts,records=records));print(stage,len(es),counts,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="--engine":
        engine(Path(sys.argv[2]),sys.argv[3],opening=opening,follow=follow,output=OUT,variant="carry",measure_defense=True)
    else:
        for stage in sys.argv[1:]:run(stage)
