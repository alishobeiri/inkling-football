"""Test the first-touch choices selected using only the training half of the clearance study."""
import json
from pathlib import Path
import sys

from select_defensive_intervention import cases,choose,fit

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_store import save


def evaluate(rows,rule):
    counts=dict(goals_for=0,goals_against=0,received=0,opponent_touched=0,positions=len(rows))
    for _,c in rows:
        result=c["outcomes"][choose(rule,c["facts"])]
        counts["goals_for"]+=result["score"][0]-c["score"][0]
        counts["goals_against"]+=result["score"][1]-c["score"][1]
        counts["received"]+=result["found_teammate"]
        counts["opponent_touched"]+=result["opponent_touch"] is not None
    return counts


if __name__=="__main__":
    p=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"runs/tinker-imitation/clearance-replays"
    design=json.loads((p/"design.json").read_text())
    assert set(design["training"]).isdisjoint(design["validation"])
    train=cases(p,design["training"])
    rule=fit(train,design["actions"],depth=1)
    report=dict(rule=rule)
    for name,rows in (("training",train),("validation",cases(p,design["validation"]))):
        report[name]={key:evaluate(rows,{"button":key}) for key in design["actions"]}
        report[name]["selected"]=evaluate(rows,rule)
    save(p/"rule-evaluation.json",report)
    print(json.dumps(report,indent=2))
