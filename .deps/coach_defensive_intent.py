"""Ask the two coaches to revise when to track, challenge, or commit upfield from completed matches."""
import json

from dotenv import load_dotenv

from branch_guard_receiver import ROOT
from football_loop import coach
from match_store import load_match,save
from test_defensive_intent import OUT


if __name__=="__main__":
    load_dotenv(ROOT/".env")
    folder=OUT/"coaching"
    folder.mkdir(exist_ok=True)
    results=json.loads((OUT/"sustained/development.json").read_text())
    evidence={m:{k:r[k] for k in ("wins","clean_wins","goals_for","goals_against","actions")} for m,r in results.items()}
    brief=("Write at most 55 words of defensive tactics. Inkling controls one player. When a carrier builds from "
           "the back, it will see if the reception was wide or backward, helper distance to the ball, whether "
           "the ball carrier faces midfield, whether our helper is the only player covering a different outlet, "
           "and whether the forward exit is open. It can choose normal movement, screen the outlet itself, or "
           "call the nearby teammate to press while screening. Elsewhere it can run with an uncovered runner or "
           "challenge a first touch. Include when to hand a runner off and abandon a press. Use observed cues "
           "and emphasize selective decisions. Full-match outcomes are comparisons of entire prompts. "
           "In the recorded example, #2 chose to track #8, released next tick, and was half a metre farther "
           "from #8 one second later. Avoid implying a single button controls the whole team. "
           "Here are the paired scores and actual choices. "+json.dumps(evidence,separators=(",",":")))
    save(folder/"evidence.json",dict(results=evidence,request=brief))
    games=[load_match(OUT/"development/commit"/f"match-{seed}.json") for seed in (12993,12994)]
    if not (folder/"fable.txt").exists():
        (folder/"fable.txt").write_text(coach(games,folder,brief).strip()+"\n")
    for name in ("astra","fable"):
        print(name,(folder/f"{name}.txt").read_text().strip(),flush=True)
