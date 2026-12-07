"""Test the single steering decision immediately after an own-half lob request."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT
from evaluate_inkling import DecisionCache
from lob_followthrough import offer,opening
from match_store import load_match, save
from measure_pass_retention import OUT as PARENT
from probe_moving_short_target import engine
from trace_native_concessions import source

OUT=PARENT/"aiming-the-pending-lob"


def scan(path):
    g=load_match(path);rows=g["decisions"]
    return [dict(tick=i,seed=g["seed"],**q) for i,r in enumerate(rows[:-130]) if (q:=offer(rows,i,r["reply"]))]


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="After a controlled outfielder first presses lob with normal possession in our own half, check the next button. Only if its effective direction remains backward, offer an upfield direction containing a currently onside runner with at least four metres of projected room. Describe the direction without promising a particular recipient. Inkling chooses its button, then resumes its usual policy. Compare identical native starting states through 13 seconds or the next goal. Require at least ten changed decisions on two medium cohorts combined, no extra goals or shots conceded, no fewer goals for, and strictly more completions or fewer goals against before proceeding."))
    paths=sorted(source(stage).glob("match-*.json"))
    pos=OUT/(stage+"-positions.json")
    if not pos.exists():
        with ProcessPoolExecutor(max_workers=3) as pool:save(pos,[q for es in pool.map(scan,paths) for q in es])
    events=json.loads(pos.read_text());seeds={q["seed"] for q in events}
    paths=[p for p in paths if int(p.stem[6:]) in seeds];rs=[]
    if paths:
        db=DecisionCache(CACHE,"",(paths[0].parent/"sampler-checkpoint.txt").read_text().strip())
        try:rs=collect(paths,stage,db,OUT,__file__)
        finally:db.db.close()
    assert len(rs)==len(events)
    stats={}
    for m in ("usual","steer"):
        a=[r["outcomes"][m] for r in rs]
        stats[m]=dict(cases=len(a),changed=sum(o["buttons"][0]!=r["event"]["key"] for o,r in zip(a,rs)),
                    completed=sum(o["first"][0]=="completed" for o in a),shots_against=sum(len(o["shots"]) for o in a),
                    gf=sum(o["gf"] for o in a),ga=sum(o["ga"] for o in a))
    save(OUT/(stage+".json"),dict(stats=stats,records=rs));print(stage,stats,flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3],opening=opening,output=OUT,variant="steer",measure_defense=True)
    else:
        for stage in sys.argv[1:]:run(stage)
