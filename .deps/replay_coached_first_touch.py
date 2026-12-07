"""Isolate the effect of actually carrying at the receiver's first control."""
from pathlib import Path
import json
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from compare_space_before_pass import engine
from evaluate_inkling import DecisionCache
from match_store import save
from receive_in_motion import lane
from test_receivers_in_motion import CARD,OUT as PARENT,player,sample

OUT=PARENT/"physical-first-touch"
MODES=("usual","one_button","six_buttons")


def intervene(rows,t,mode):
    return lane(rows[t]["state"])[0],1 if mode=="one_button" else 6


def start(rows,seed):
    card=json.loads(CARD.read_text())
    return card["decision"]+34 if seed==card["seed"] else sample(rows,seed)


def main():
    from dotenv import load_dotenv
    OUT.mkdir(parents=True,exist_ok=True)
    design=json.loads((PARENT/"design.json").read_text())
    frozen_json(OUT/"design.json",dict(archives=design["archives"],coaching_case=design["coached_seed"],
        method="Keep the incoming ball, receiver, and every previous button fixed. Isolate the consequence of "
        "steering into the visible open lane on first control for one native button or up to six ticks of "
        "continuous control. Resume the unmodified incumbent afterward. The original trajectory, the two "
        "interventions and their subsequent ball and goal outcomes are checked by native replay. Report the "
        "coached position separately from the same randomly chosen receptions in 40 independent full matches."))
    load_dotenv(ROOT/".env")
    card=json.loads(CARD.read_text())
    p=ROOT/card["match"]
    cache=DecisionCache(CACHE,"",(p.parent/"sampler-checkpoint.txt").read_text().strip())
    try:
        for name,paths in (("coached",[p]),("independent",list(map(Path,design["archives"])))):
            cases=collect(paths,"interventions",cache,OUT,__file__)
            result={}
            for m in MODES:
                arms=[r["arms"][m] for r in cases]
                result[m]=dict(n=len(cases),carried_metres_first_06s=round(sum(a["carried_first_06s"] for a in arms)/max(1,len(arms)),3),
                    rival_controls_within_2s=sum(a["end"][1]=="opponent" and a["end"][0]<=20 for a in arms),
                    goals=[sum(a["goals"][k] for a in arms) for k in (0,1)])
            save(OUT/(name+".json"),result)
            print(name,result,flush=True)
    finally:
        cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],output=OUT,modes=MODES,policy=player,sample_event=start,
               receipt_metrics=True,intervention=intervene)
    else:
        main()
