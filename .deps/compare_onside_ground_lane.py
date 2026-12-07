"""Evaluate forward onside outlets with sufficient lane clearance in medium and hard matches."""
import json,sys
from compare_forward_onside import SOURCE
from compare_dribble_pursuit import compare
from compare_referee_offsides import review
from kick_release_aim import SYSTEM
from release_lane_safety import briefing
from probe_contested_outlet import OFFICIAL
OUT=SOURCE/"clear-ground-lane-matches"
SEEDS={"development":{"hard":list(range(16825,16845)),"medium":list(range(16825,16835))},
       "confirmation":{"hard":list(range(16845,16885)),"medium":list(range(16845,16865))}}
def run(stage):
    assert json.loads((SOURCE/"ground-lane-retrospective.json").read_text())["passed"]
    assert json.loads((SOURCE/"lane_reserve-paired.json").read_text())["passed"]
    if stage=="confirmation":assert json.loads((OUT/"development.json").read_text())["selected"]=="guard"
    compare(stage,OUT,SEEDS,{"usual":"Current offside-aware player",
        "guard":"Offer the forward onside outlet at pass-button release only when opponents leave the ground passing lane open both now and through the estimated kick."},
        "release_lane_safety",briefing,SYSTEM,OFFICIAL)
    if stage!="design":review(OUT,stage)
if __name__=="__main__":run(sys.argv[1])
