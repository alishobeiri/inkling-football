"""Give both coaches medium development evidence and freeze the resulting defensive briefings."""
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from dotenv import load_dotenv
from defensive_switch import SWITCH_RULES
from football_loop import coach
from match_store import load_match,save
from phase_controls import PRESSURE_RULES
from player_context import system_prompt

BASE=ROOT/"runs/tinker-imitation/scout-corrected-goal-search"
if __name__=="__main__":
    load_dotenv(ROOT/".env")
    review=BASE/"box-coaching"
    review.mkdir(exist_ok=True)
    study=json.loads((ROOT/"runs/tinker-imitation/defensive-buttons/frozen-rule-evaluation.json").read_text())
    matches=[load_match(BASE/f"match-{s}.json") for s in (45,59,1713)]
    request=("Return one compact defensive briefing, at most 65 words, using the geometry of the situation. "
             "The prompt only appears when the carrier or loose ball threatens our defensive third. "
             "It tells @ if they are goal-side, if another defender covers goal, whether the play is wide or central, "
             "and whether @ can reach the interception immediately. Buttons are labelled by effect. "
             "Choose between meeting the next touch, covering the shooting line to the post our keeper leaves exposed, "
             "accelerating on an aligned route, and slowing down for close contact. In a separate variant a switch "
             "or calling a teammate to press may be offered. Cover both, but mention them only when offered. "
             "In 113 separate replayed threats, selective teammate press/switch scored four and conceded six, versus "
             "two scored and six conceded normally. These replays do not show reduced concessions. Several full-game "
             "concessions followed a central shot or a diagonal ball across our box; another followed losing the ball "
             "immediately after our defender regained it. Limit this instruction to off-ball outfield defending.")
    save(review/"evidence.json",dict(training_example_seeds=[g["seed"] for g in matches],request=request,button_study=study))
    file=review/"final-advice.txt"
    if not file.exists():
        answer=coach(matches,review,request).strip()
        file.write_text(answer+"\n")
    full_advice=file.read_text().strip()
    paragraphs=[p for p in full_advice.split("\n\n") if p.startswith("Defending off the ball")]
    advice=paragraphs[0] if len(paragraphs)==1 else full_advice
    if not advice or len(advice.split())>165:
        raise ValueError("Expected a short coaching instruction")
    tree=study["rule"]
    assert (tree["field"],tree["left"]["button"],tree["right"]["field"])==("beaten","b","distance")
    for mode in ("geometry","handoff"):
        folder=BASE/("box-"+mode)
        folder.mkdir(exist_ok=True)
        shutil.copyfile(BASE/"tactics.txt",folder/"tactics.txt")
        cfg=json.loads((BASE/"features.json").read_text())
        system=system_prompt(12,"11_vs_11_stochastic",1,advice)
        if mode=="handoff":
            cfg.update(pressure={},defensive_switch={})
            system+="\n"+PRESSURE_RULES+"\n"+SWITCH_RULES
        cfg["box_defense"]=dict(mode=mode,system=system,start_x=-.4 if mode=="handoff" else -.55,
                                beaten=tree["threshold"],distance=tree["right"]["threshold"])
        save(folder/"features.json",cfg)
    print(advice,flush=True)
