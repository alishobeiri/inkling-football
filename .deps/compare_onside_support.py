"""Compare the onside support pass and its follow-up using the newly confirmed keeper-backpass player."""
import sys
from compare_dribble_pursuit import ROOT,compare
from compare_referee_offsides import review
from test_contested_clearance import SOURCE
from onside_support import SYSTEM,briefing

OUT=ROOT/"runs/hard-development/onside-support"
SEEDS={"development":{"hard":list(range(15925,15945)),"medium":list(range(15925,15935))},
       "confirmation":{"hard":list(range(15945,15985)),"medium":list(range(15945,15965))}}
ARMS={"usual":"Current keeper-backpass player","guard":"Offer a visibly onside support runner instead of a marginal forward pass under pressure and recheck the short lane after turning."}

if __name__=="__main__":
    stage=sys.argv[1]
    compare(stage,OUT,SEEDS,ARMS,"onside_support",briefing,SYSTEM,SOURCE)
    if stage!="design":review(OUT,stage)
