"""Compare reconsidering the actual pass with the same frozen single-player baseline."""
import json
import sys
from compare_dribble_pursuit import compare
from compare_referee_offsides import review
from label_offside_attempts import OUT as LEARNED
from offside_attempt import SYSTEM
from pass_review import briefing
from test_contested_clearance import SOURCE

OUT=LEARNED/"after-choice"
SEEDS={"development":{"hard":list(range(16165,16185)),"medium":list(range(16165,16175))},
       "confirmation":{"hard":list(range(16185,16225)),"medium":list(range(16185,16205))}}
ARMS={"usual":"Current frozen player","guard":"Only interrupt an actual chosen pass that trips the referee-risk warning. Let the model choose a safer route before the simulator advances."}
if __name__=="__main__":
    stage=sys.argv[1]
    assert json.loads((LEARNED/"reserved-validation.json").read_text())["passed"]
    compare(stage,OUT,SEEDS,ARMS,"pass_review",briefing,SYSTEM,SOURCE,json.loads((LEARNED/"warning-model.json").read_text()))
    if stage!="design":review(OUT,stage)
