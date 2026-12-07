"""Test the frozen warning against the incumbent with both the native referee and match score."""
import json
import sys
from label_offside_attempts import OUT
from compare_dribble_pursuit import compare
from compare_referee_offsides import review
from test_contested_clearance import SOURCE
from offside_attempt import SYSTEM,briefing

SEEDS={"development":{"hard":list(range(16105,16125)),"medium":list(range(16105,16115))},
       "confirmation":{"hard":list(range(16125,16165)),"medium":list(range(16125,16145))}}
ARMS={"usual":"Frozen passing player","guard":"Warn on open-play pass requests with high estimated referee risk and give Inkling a choice of safer routes."}
if __name__=="__main__":
    stage=sys.argv[1]
    assert json.loads((OUT/"reserved-validation.json").read_text())["passed"]
    compare(stage,OUT/"paired",SEEDS,ARMS,"offside_attempt",briefing,SYSTEM,SOURCE,json.loads((OUT/"warning-model.json").read_text()))
    if stage!="design":review(OUT/"paired",stage)
