"""Compare the receiver's first-touch prompt on complete native hard and medium fixtures."""
import json
import sys

from compare_dribble_pursuit import ROOT, compare
from return_first_touch import SYSTEM,briefing

OUT=ROOT/"runs/hard-development/return-first-touch"
SEEDS={"development":{"hard":list(range(15665,15685)),"medium":list(range(15665,15675))},
       "confirmation":{"hard":list(range(15685,15725)),"medium":list(range(15685,15705))}}

if __name__=="__main__":
    for phase in ("development","reserved"):
        d=json.loads((OUT.parent/"possession-choices/first-touch"/(phase+".json")).read_text())
        a,b=d["back"],d["move"]
        assert b["lost"]<a["lost"] and b["gf"]>=a["gf"] and b["ga"]<=a["ga"]
    compare(sys.argv[1],OUT,SEEDS,{"usual":"Current player","move":"Offer the receiver a first touch into a clear four-metre lane away from the nearest marker after a completed backward short pass."},"return_first_touch",briefing,SYSTEM)
