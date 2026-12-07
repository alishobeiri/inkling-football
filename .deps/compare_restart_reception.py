"""Test where to meet or cover the opponent's projected first controlled touch from a long free kick."""
import json
import sys
from compare_dribble_pursuit import ROOT,compare
from test_contested_clearance import SOURCE
from restart_reception import SYSTEM,briefing
from fit_restart_reception import OUT

SEEDS={"development":{"hard":list(range(15985,16005)),"medium":list(range(15985,15995))},
       "confirmation":{"hard":list(range(16005,16045)),"medium":list(range(16005,16025))}}
ARMS={"usual":"Current keeper-backpass player","meet":"Approach where the ball can be controlled after dropping.",
      "cover":"Stay between the goal and the location of the expected first controlled touch."}

if __name__=="__main__":
    result=json.loads((OUT/"validation.json").read_text())["test"]
    assert all(result[k]["reception_error_m"]<result[k]["drop_error_m"] for k in ("all","their_touch"))
    compare(sys.argv[1],OUT/"paired",SEEDS,ARMS,"restart_reception",briefing,SYSTEM,SOURCE,
            dict(model=json.loads((OUT/"model.json").read_text())))
