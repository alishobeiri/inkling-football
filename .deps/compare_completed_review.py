"""Test a complete, rechecked ground pass after Inkling redirects its own risky pass."""
import json
import sys
from compare_dribble_pursuit import compare
from compare_referee_offsides import review
from label_offside_attempts import OUT as LEARNED
from offside_attempt import SYSTEM
from pass_review import briefing
from test_contested_clearance import SOURCE

OUT=LEARNED/"complete-review"
SEEDS={"development":{"hard":list(range(16225,16245)),"medium":list(range(16225,16235))},
       "confirmation":{"hard":list(range(16245,16285)),"medium":list(range(16245,16265))}}
ARMS={"usual":"Current frozen player","guard":"Reconsider a risky pass actually chosen by Inkling. If Inkling turns to a named support runner, recheck their line and lane, offer the pass and maintain its aim through contact."}
if __name__=="__main__":
    stage=sys.argv[1]
    compare(stage,OUT,SEEDS,ARMS,"pass_review",briefing,SYSTEM,SOURCE,dict(json.loads((LEARNED/"warning-model.json").read_text()),finish_route=True))
    if stage!="design":review(OUT,stage)
