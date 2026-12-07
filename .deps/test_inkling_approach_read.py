"""Let the frozen hosted player choose whether to change its approach to a loose ball."""
from pathlib import Path
import json
import sys
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache
from incoming_ball_approach import SYSTEM
from match_store import save
from test_incoming_ball_approaches import OUT as MECHANICS,engine,files,plan,totals

OUT=MECHANICS/"inkling-reads-the-approach"


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    assert all((MECHANICS/(s+".json")).exists() for s in ("training_early","training_later"))
    frozen_json(OUT/"design.json",dict(system=SYSTEM,method="Two early 20-match groups supplied the mechanical comparison. On separate development and confirmation cohorts offer the existing button versus steering the approach for the reachable first touch. Hosted Inkling chooses each changed button, including whether to continue. Replay the original branch exactly to the goal or ten seconds on all positions. Advance to fresh full games only with lower total goals or shots allowed, no more goals against, no fewer goals for, no fewer secured arrivals, and at least ten changed openings. Report both groups."))
    es=plan(stage);seeds={e["seed"] for e in es}
    paths=[p for p in files(stage) if int(p.stem[6:]) in seeds]
    db=DecisionCache(CACHE,"",(paths[0].parent/"sampler-checkpoint.txt").read_text().strip())
    try:records=collect(paths,stage,db,OUT,__file__)
    finally:db.db.close()
    assert len(records)==len(es)
    stats={m:totals(records,lambda r:m) for m in ("usual","read")}
    for m in stats:
        stats[m]["changed_openings"]=sum(r["outcomes"][m]["buttons"][0]!=r["event"]["key"] for r in records)
    save(OUT/(stage+".json"),dict(stats=stats,records=records));print(stage,stats,flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3],output=OUT,modes=("usual","read"))
    else:
        for stage in sys.argv[1:]:run(stage)
