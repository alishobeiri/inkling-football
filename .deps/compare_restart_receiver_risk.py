"""Evaluate only the predicted opponent receptions against the same incumbent on fresh seeds."""
import json
import sys
from compare_dribble_pursuit import compare
from compare_restart_reception import OUT as RESTART, SOURCE
from restart_receiver_risk import SYSTEM,briefing

OUT=RESTART/"likely-opponent"
SEEDS={"development":{"hard":list(range(16045,16065)),"medium":list(range(16045,16055))},
       "confirmation":{"hard":list(range(16065,16105)),"medium":list(range(16065,16085))}}
ARMS={"usual":"Current keeper-backpass player","meet":"Move to the predicted first controlled touch only on a long free kick with at least 75 percent predicted probability of the opponent getting there first."}

if __name__=="__main__":
    assert json.loads((RESTART/"receiver-validation.json").read_text())["passed"]
    extra=dict(model=json.loads((RESTART/"model.json").read_text()),probability=json.loads((RESTART/"receiver-probability.json").read_text()),threshold=.75)
    compare(sys.argv[1],OUT,SEEDS,ARMS,"restart_receiver_risk",briefing,SYSTEM,SOURCE,extra)
