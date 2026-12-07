"""Ask both coaches to use recent clearance and pass evidence when briefing Inkling on a regain."""
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from dotenv import load_dotenv
from football_loop import coach
from match_store import load_match,save
from player_context import system_prompt

if __name__=="__main__":
    load_dotenv(ROOT/".env")
    base=ROOT/"runs/tinker-imitation/scout-corrected-goal-search"
    first=base/"first-touch-wide-clearance"
    dest=base/"coached-first-touch"
    dest.mkdir(exist_ok=True)
    audit=json.loads((first/"decision-audit-20.json").read_text())
    trials=json.loads((base.parent/"clearance-replays/rule-evaluation.json").read_text())
    passing=json.loads((first/"matched-passing.json").read_text())
    games=[load_match(first/f"match-{s}.json") for s in range(1701,1721)]
    # Include actual sequences where the new tactic still conceded, along with one clean win.
    examples=[g for g in games if g["score"][1]>0][:3]+[next(g for g in games if not g["score"][1])]
    request=("Write a stand-alone pitch instruction, one paragraph up to 50 words, for an outfield player "
             "on the first few touches after receiving the ball in our defensive third. The observation now reports "
             "the held movement, nearby pressure, whether it finds an open short receiver, and whether the "
             "last button was a kick. Direction is sticky, so once facing the wing they can kick without another turn. "
             "A turn toward the near wing or a loft on that heading and the usual play are offered. A safe short outlet "
             "is optionally offered. Cover when to use those choices to protect the goal and build a passing move. "
             "In matched full games the previous cue won 20/20 and conceded 7, versus 19/20 and 7. "
             "Some full games still conceded after a defensive turnover. Don't mention trial counts or seeds in the advice. "
             "Keep this particular instruction about first touches only. Completed replay windows: "+json.dumps(
                  {"validation":trials["validation"],"actual_choices":audit["counts"],"passes":passing["after"]}))
    save(dest/"evidence.json",dict(seeds=[g["seed"] for g in examples],request=request))
    file=dest/"coach-advice.txt"
    if not file.is_file():
        file.write_text(coach(examples,dest,request).strip()+"\n")
    advice=file.read_text().strip()
    if not advice:
        raise ValueError("Missing football instruction from coaches")
    cfg=json.loads((base/"features.json").read_text())
    cfg["clearance_followthrough"]=dict(system=system_prompt(12,"11_vs_11_stochastic",1,advice))
    save(dest/"features.json",cfg)
    shutil.copyfile(base/"tactics.txt",dest/"tactics.txt")
    print(advice,flush=True)
