"""Review early outfield chances in the actual moves that ended in a conceded goal."""
import json
from pathlib import Path
import sys

from branch_return_run import collect
from compare_dribble_pursuit import CACHE,ROOT
from compare_space_before_pass import engine
from defender_before_keeper import choice,race
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from test_defender_before_keeper import COVER,MODES,OUT,archives,player,switch_model


def cases():
    coverage=json.loads((COVER/"concession-coverage.json").read_text())["goals"]
    paths={int(p.stem[6:]):p for p in archives()}
    selected=[]
    for g in coverage:
        if not g["keeper_exposed_ticks"]:
            continue
        t=g["tick"];path=paths[g["seed"]];rows=load_match(path)["decisions"]
        first=min(g["keeper_exposed_ticks"])
        start=t-1
        while start>max(0,t-50):
            z=rows[start-1]["state"]
            if z["mode"]!="normal" or z["possession"][0]==0 or z["score"]!=rows[t-1]["state"]["score"]:
                break
            start-=1
        options=[i for i in range(start,first) if race(rows[i]["state"])]
        if not options:
            continue
        available=[i for i in options if not rows[i].get("target_comparison") and
                   choice(rows,i,rows[i]["reply"],switch_model())]
        selected.append(dict(seed=g["seed"],goal=t,path=str(path),first_possible=options[0],
                             earlier_decision=available[0] if available else None))
    return selected


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    selected=cases()
    assert len({r["seed"] for r in selected})==len(selected)
    save(OUT/"conceded-positions.json",selected)
    paths=[Path(r["path"]) for r in selected if r["earlier_decision"] is not None]
    cache=DecisionCache(CACHE,"",(paths[0].parent/"sampler-checkpoint.txt").read_text().strip())
    try:
        rows=collect(paths,"conceded-replays",cache,OUT,__file__)
    finally:
        cache.db.close()
    compare={}
    for m in MODES:
        arms=[r["arms"][m] for r in rows]
        compare[m]=dict(positions=len(arms),first_button_changed=sum(a["buttons"][0]!=r["arms"]["usual"]["buttons"][0] for a,r in zip(arms,rows)),
                        goals_15s=[sum(a["goals_15s"][k] for a in arms) for k in (0,1)],
                        goals_30s=[sum(a["goals"][k] for a in arms) for k in (0,1)])
    save(OUT/"conceded-replays.json",dict(selected=len(selected),outcomes=compare))
    print("Known concessions",len(selected),compare,flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        positions=json.loads((OUT/"conceded-positions.json").read_text())
        ticks={r["seed"]:r["earlier_decision"] for r in positions}
        engine(Path(sys.argv[2]),sys.argv[3],sample_event=lambda rows,seed:ticks[seed],output=OUT,
               modes=MODES,policy=player,phase_tag="defender_first",defensive_metrics=True,keeper_metrics=True)
    else:
        main()
