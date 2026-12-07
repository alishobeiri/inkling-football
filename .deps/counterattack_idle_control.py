"""Change the opening to idle, then resume the usual player from the same transition."""
import json
import os
from pathlib import Path
import sys

from branch_return_run import collect
from compare_dribble_pursuit import CACHE,ROOT
import compare_space_before_pass as replay
from evaluate_inkling import DecisionCache
from fit_counterattack_actions import splits
from match_store import save
from test_counterattack_opening import OUT, known, sample, player
from test_cover_behind_keeper import archives
from test_first_time_regain_outlet import OUT as PRIOR


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    ps=splits()["hosted"]
    known_seeds={r["seed"] for r in json.loads((PRIOR/"attacking-turnover-counters.json").read_text())["goals"]}
    cache=DecisionCache(CACHE,"",(ps[0].parent/"sampler-checkpoint.txt").read_text().strip())
    try:
        for stage,paths in (("known",[p for p in archives() if int(p.stem[6:]) in known_seeds]),("hosted",ps)):
            os.environ["INKLING_COUNTER_CONTROL_SET"]=stage
            dest=OUT/"idle-control"/stage
            dest.mkdir(exist_ok=True,parents=True)
            cases=collect(paths,"interventions",cache,dest,__file__)
            data=[c["arms"]["idle"] for c in cases]
            report=dict(starts=len(data),changed=sum(c["arms"]["idle"]["buttons"][0]!=c["arms"]["usual"]["buttons"][0] for c in cases),
                regains=sum(a["regain_before_restart"] is not None and a["regain_before_restart"]<=50 for a in data),
                forward_passes=sum(a["first_receiver_4s"] is not None and a["first_receiver_4s"][1]>=3 for a in data),
                advance_m=round(sum(a["peak_opponent_progress_4s"] for a in data),2),
                goals=[sum(a["goals"][k] for a in data) for k in (0,1)])
            save(dest/"summary.json",report)
            print(stage,report,flush=True)
    finally:
        cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        stage=os.environ["INKLING_COUNTER_CONTROL_SET"]
        replay.HORIZON=200 if stage=="known" else 300
        replay.engine(Path(sys.argv[2]),"interventions",sample_event=known if stage=="known" else sample,
            output=OUT/"idle-control"/stage,modes=("usual","idle"),policy=player,
            intervention=lambda rows,t,mode:("5",1),defensive_metrics=True,counter_metrics=True)
    else:
        main()
