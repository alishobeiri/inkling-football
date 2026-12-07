"""Evaluate the backward-loft warning on paired native 11v11 matches."""
import sys
import json
from audit_backward_flights import main as audit
from compare_dribble_pursuit import ROOT, compare, eligible
from backward_loft import SYSTEM,briefing
from match_store import save

OUT=ROOT/"runs/hard-development/backward-lofts"
SEEDS={"development":{"hard":list(range(15735,15755)),"medium":list(range(15735,15745))},
       "confirmation":{"hard":list(range(15755,15795)),"medium":list(range(15755,15775))}}
ARMS={"usual":"Existing player","ground":"Use a ground outlet, turn or upfield clearance when a proposed lob goes backward or the keeper is being challenged.",
      "ground_aim":"Apply the loft warning and protect the original heading of a queued ground pass if a later button would redirect it toward our own end."}

def run(stage):
    compare(stage,OUT,SEEDS,ARMS,"backward_loft",briefing,SYSTEM)
    if stage=="design":return
    path=OUT/(stage+".json")
    summary=json.loads(path.read_text())
    groups={}
    for mode in summary["results"]:
        groups[mode]={}
        for level in ("medium","hard"):
            folder=OUT/stage/level/mode
            audit(folder,folder/"backward-flights.json")
            groups[mode][level]=json.loads((folder/"backward-flights.json").read_text())["groups"]["own_half"]
    def count(mode,outcome=None):
        groups_by_level=groups[mode].values()
        return sum(v["outcome"].get(outcome,0) if outcome else v["count"] for v in groups_by_level)
    baseline=summary["results"]["usual"]
    candidates=[m for m,s in summary["results"].items() if m!="usual" and eligible(s,baseline)
                and count(m)<=count("usual")
                and count(m,"goal_against_before_next_possession")<=count("usual","goal_against_before_next_possession")]
    def quality(m):
        h=summary["results"][m]["hard"]
        return (h["clean_wins"],-h["goals_against"],-count(m,"goal_against_before_next_possession"),-count(m),h["goals_for"])
    summary.update(selected=max(candidates,key=quality,default=None),flight_groups=groups)
    save(path,summary)
    print("selected with flight outcomes",summary["selected"],flush=True)


if __name__=="__main__":run(sys.argv[1])
