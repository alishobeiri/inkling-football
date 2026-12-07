"""Isolate one early pass request from a neutral input and the subsequent coaching."""
from pathlib import Path
import json
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,CACHE
from compare_space_before_pass import engine
from evaluate_inkling import DecisionCache
from match_store import save
from test_first_time_regain_outlet import OUT as PARENT,player

OUT=PARENT/"opening-only"
MODES=("usual","idle","short","long")


def load_cases():
    return [r for r in json.loads((PARENT/"known-selections.json").read_text()) if r["group"]]


def effect(rows,t,m):
    return {"short":"p","long":"l","idle":"5"}[m],1


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    cases=load_cases();paths=[Path(r["path"]) for r in cases]
    assert len(paths)==len({p.name for p in paths})
    frozen_json(OUT/"design.json",dict(positions=[(r["seed"],r["tick"]) for r in cases],method=
        "At exactly the seven eligible historical concessions, replace only the first input with idle, short pass, "
        "or long pass. Afterwards restore the unchanged incumbent context and let hosted Inkling respond to each "
        "live state. Control cases repeat the archived policy. Verify six snapshots per thirty-second replay and "
        "compare the number of moves that end in a conceded goal in fifteen and thirty seconds. These cases were "
        "selected by the original adverse outcome and cannot estimate full-match performance."))
    cache=DecisionCache(CACHE,"",(paths[0].parent/"sampler-checkpoint.txt").read_text().strip())
    try:
        rows=collect(paths,"interventions",cache,OUT,__file__)
    finally:
        cache.db.close()
    stats={}
    for m in MODES:
        arms=[r["arms"][m] for r in rows]
        stats[m]=dict(positions=len(arms),conceded_15s=sum(a["goals_15s"][1] for a in arms),
                      moves_conceding_30s=sum(a["goals"][1]>0 for a in arms),
                      goals_30s=[sum(a["goals"][k] for a in arms) for k in (0,1)])
    save(OUT/"results.json",stats);print("single button",stats,flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        ticks={r["seed"]:r["tick"] for r in load_cases()}
        engine(Path(sys.argv[2]),"interventions",sample_event=lambda rows,seed:ticks[seed],output=OUT,
               modes=MODES,policy=lambda m:player("usual"),intervention=effect,defensive_metrics=True)
    else:
        main()
