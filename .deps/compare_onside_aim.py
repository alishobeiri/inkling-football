"""Compare rechecking a proposed aim change before pass contact on matched full games."""
import json,sys
from compare_dribble_pursuit import compare
from compare_contested_outlet import SEEDS
from compare_referee_offsides import review
from pass_aim_change import SYSTEM,briefing
from probe_contested_outlet import OFFICIAL, BASE

OUT=BASE.parent/"onside-aim-through-contact"
def run(stage):
    if stage=="confirmation":
        assert json.loads((OUT/"development.json").read_text())["selected"]=="guard"
        assert json.loads((OUT/"development.json").read_text())["offside_gate"]
    compare(stage,OUT,SEEDS,{"usual":"Frozen offside-aware player","guard":"Offer to preserve the onside aim only when an actual subsequent steering choice points toward a runner at risk before the kick."},"pass_aim_change",briefing,SYSTEM,OFFICIAL)
    if stage!="design":review(OUT,stage)
if __name__=="__main__":run(sys.argv[1])
