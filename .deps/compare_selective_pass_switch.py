"""Measure whether avoiding redundant or misdirected switches preserves clean wins over full fixtures."""
import json,sys
from audit_final_receptions import OUT as PARENT
from compare_dribble_pursuit import compare
from pass_defender_assignment import SWITCH_SYSTEM
from probe_contested_outlet import OFFICIAL
from selective_pass_switch import briefing
from match_store import save
OUT=PARENT/"full-selective"
SEEDS={"development":{"hard":list(range(16705,16725)),"medium":list(range(16705,16715))},
    "confirmation":{"hard":list(range(16725,16765)),"medium":list(range(16725,16745))}}
def run(stage):
    f=json.loads((PARENT/"forecast.json").read_text())
    d=json.loads((PARENT/"native-switch/model-check.json").read_text())
    outcomes=json.loads((PARENT/"native-switch/scoring-branches.json").read_text())
    assert d["passed"] and all(k["all"]["delta"]["ga"]<0 and k["all"]["delta"]["gf"]-k["all"]["delta"]["ga"]>0 for k in outcomes["groups"].values())
    OUT.mkdir(exist_ok=True)
    save(OUT/"study.json",dict(branch_gate=outcomes["passed"],purpose="Separate exploratory evaluation. Predicting the native switch destination prevented concessions and improved goal difference on two independent short-rollout sets. One fewer goal for on the second set failed the short-branch scoring condition. Check complete match scorelines and clean wins on preassigned seeds before accepting any change."))
    if stage=="confirmation":assert json.loads((OUT/"development.json").read_text())["selected"]=="selective"
    compare(stage,OUT,SEEDS,{"usual":"Frozen offside-aware player","selective":"Offer one early switch only when the game is likely to give us the intended inside defender and unlikely to give us that defender automatically."},
        "selective_pass_switch",briefing,SWITCH_SYSTEM,OFFICIAL,dict(forecast={k:f[k] for k in ("path","sha256","confidence")},delivery={k:d[k] for k in ("path","sha256","cut","auto")}))
if __name__=="__main__":run(sys.argv[1])
