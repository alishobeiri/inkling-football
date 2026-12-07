"""Compare the recovery condition selected on forked runs with the frozen offside-aware player."""
import json,sys
from compare_dribble_pursuit import compare
from probe_contested_outlet import OUT,OFFICIAL
from contested_outlet import SYSTEM,intervention
from player_context import messages_at
from phase_controls import options,keys_for
from sampling_protocol import displayed_keys

SEEDS={"development":{"hard":list(range(16345,16365)),"medium":list(range(16345,16355))},
       "confirmation":{"hard":list(range(16365,16405)),"medium":list(range(16365,16385))}}
def verify_cue(g,i):
    cfg=g["features"]["contested_outlet"]
    cue=intervention(g["decisions"],i,cfg["mode"],cfg.get("when","always"))
    if not cue or messages_at(g,i)[0]["content"]!=SYSTEM:return None
    fs=g["features"].copy();fs.pop("contested_outlet")
    pair=messages_at(dict(g,features=fs),i)
    text=pair[1]["content"];keys=displayed_keys(text,keys_for(*options(fs)))
    prior=text.split("preference is ",1)[1][0] if "preference is " in text else next(iter(keys))
    return cue[0],prior,cue[1]
def main(stage):
    v=json.loads((OUT/"context-validation.json").read_text())
    assert v["passed"]
    mode,when=v["mode"],v["condition"]
    compare(stage,OUT/"paired",SEEDS,{"usual":"Frozen offside-aware player",mode:f"First-time {mode} in a contested touch when {when}."},
            "contested_outlet",verify_cue,SYSTEM,OFFICIAL,dict(when=when))
if __name__=="__main__":main(sys.argv[1])
