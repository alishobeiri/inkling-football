"""Test the independently validated receiver-agreement condition in full games."""
import json,sys
from compare_dribble_pursuit import compare
from compare_onside_aim import OUT as BROAD
from compare_referee_offsides import review
from pass_aim_change import SYSTEM,briefing
from probe_contested_outlet import OFFICIAL
OUT=BROAD.parent/"onside-aim-agreement"
SEEDS={"development":{"hard":list(range(16405,16425)),"medium":list(range(16405,16415))},
       "confirmation":{"hard":list(range(16425,16465)),"medium":list(range(16425,16445))}}
def run(stage):
    check=json.loads((BROAD/"pass-value/selective-validation.json").read_text())
    assert check["passed"] and check["selected"]=="both_distances"
    if stage=="confirmation":
        d=json.loads((OUT/"development.json").read_text())
        assert d["offside_gate"] and d["selected"]=="guard"
    compare(stage,OUT,SEEDS,{"usual":"Frozen offside-aware player","guard":"Reconsider turning away from an onside pass when both the requested pass length and a short pass on the new heading point to the same runner at risk. Follow the accepted aim through contact."},
            "pass_aim_change",briefing,SYSTEM,OFFICIAL,dict(agreement=True))
    if stage!="design":review(OUT,stage)
if __name__=="__main__":run(sys.argv[1])
