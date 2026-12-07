"""Test a validated single-defender coverage change in matched full medium and hard matches."""
import json,sys
from compare_dribble_pursuit import compare
from audit_final_receptions import OUT
from probe_contested_outlet import OFFICIAL
from pass_defender_assignment import SYSTEM,SWITCH_SYSTEM,briefing
from phase_controls import options,keys_for
from player_context import messages_at
from sampling_protocol import displayed_keys

def verify_cue(game,i):
    fs=game["features"].copy()
    if "delayed_pass_switch" in fs:
        from delayed_pass_switch import briefing as read_cue
        cfg=fs.pop("delayed_pass_switch")
    else:
        read_cue=briefing
        cfg=fs.pop("pass_defender_assignment")
    cue=read_cue(game,i)
    if not cue or messages_at(game,i)[0]["content"]!=cfg["system"]:return None
    ordinary=messages_at(dict(game,features=fs),i)[1]["content"]
    buttons=displayed_keys(ordinary,keys_for(*options(fs)))
    usual=ordinary.split("preference is ",1)[1][0] if "preference is " in ordinary else next(iter(buttons))
    return cue[0],usual,cue[2]

def run(kind,stage):
    base={"switch":16465,"mark":16525,"second":16585,"delay":16645}[kind]
    seeds={"development":{"hard":list(range(base,base+20)),"medium":list(range(base,base+10))},
           "confirmation":{"hard":list(range(base+20,base+60)),"medium":list(range(base+20,base+40))}}
    if kind in ("switch","mark"):
        p=OUT/(("mark-" if kind=="mark" else "")+"condition-reserve.json")
        result=json.loads(p.read_text());assert result["passed"]
        mode,c=result["mode"],result["condition"]
    else:
        result=json.loads((OUT/(kind+"-reserve.json")).read_text());assert result["passed"]
        mode,c=result["selected"],"always"
    model=json.loads((OUT/"forecast.json").read_text());dest=OUT/("full-"+kind)
    if stage=="confirmation":assert json.loads((dest/"development.json").read_text())["selected"]==mode
    compare(stage,dest,seeds,{"usual":"Frozen offside-aware player",mode:f"Read the incoming pass and use {mode} on the validated condition {c}."},
        "delayed_pass_switch" if kind=="delay" else "pass_defender_assignment",
        verify_cue,SWITCH_SYSTEM if kind in ("switch","delay") else SYSTEM,OFFICIAL,
        dict(forecast={k:model[k] for k in ("path","sha256","confidence")},condition=c))
if __name__=="__main__":run(*sys.argv[1:])
