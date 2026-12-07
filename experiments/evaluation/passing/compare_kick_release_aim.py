"""Fresh full matches for a validated release-time onside pass choice."""
import json,sys
from check_kick_release_aim import OUT as AUDIT
from compare_dribble_pursuit import compare
from compare_referee_offsides import review
from kick_release_aim import SYSTEM,briefing
from probe_contested_outlet import OFFICIAL

OUT=AUDIT/"full-matches"
SEEDS={"development":{"hard":list(range(16765,16785)),"medium":list(range(16765,16775))},
       "confirmation":{"hard":list(range(16785,16825)),"medium":list(range(16785,16805))}}

def run(stage):
    rule=json.loads((AUDIT/"release-validation.json").read_text())["rule"]
    assert all(json.loads((AUDIT/(k+"-paired.json")).read_text())["passed"] for k in ("test","fresh"))
    if stage=="confirmation":assert json.loads((OUT/"development.json").read_text())["selected"]=="guard"
    compare(stage,OUT,SEEDS,{"usual":"Current offside-aware player",
        "guard":"At the first release of a buffered pass, offer the open onside teammate when the proposed heading points to an at-risk runner."},
        "kick_release_aim",briefing,SYSTEM,OFFICIAL,dict(rule=rule))
    if stage!="design":review(OUT,stage)
if __name__=="__main__":run(sys.argv[1])
