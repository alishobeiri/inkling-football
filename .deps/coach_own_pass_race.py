"""Have both coaches review the two different ways an own-half pass can be lost."""
import json

from dotenv import load_dotenv
from branch_runner_or_carrier import ROOT
from fit_own_pass_race import OUT
from football_loop import coach
from match_store import load_match,save
from test_central_regain import OUT as PREVIOUS


if __name__=="__main__":
    load_dotenv(ROOT/".env")
    folder=OUT/"coaching"
    folder.mkdir(exist_ok=True)
    lost=json.loads((PREVIOUS/"controller-during-flight.json").read_text())["counts"]
    evaluation=json.loads((OUT/"forecast.json").read_text())["metrics"]["test"]
    games=[load_match(PREVIOUS/"development/first-touch"/f"match-{n}.json") for n in (13531,13536)]
    request=("Give a maximum of 45 words of instructions for one specific situation: our own pass "
             "has ALREADY left the passer and control is now on a teammate. The model will see the "
             "estimated time advantage to the ball, whether another teammate already covers the "
             "inside route, and options for running toward the ball or between an opponent's likely "
             "touch and goal. Decide when to commit and when to cover. Use only available choices. "
             "These data come from real matches. After earlier first-touch instructions the team "
             "conceded 14 times versus 9 in the same 16 fixtures. The risk forecast checks the next "
             "actual touch and is imperfect. No general teaching about passing before a kick; this "
             "instruction will only be displayed after it. "
             +json.dumps(dict(outlets=lost,held_out_forecasts=evaluation)))
    save(folder/"evidence.json",dict(request=request))
    if not (folder/"fable.txt").exists():
        (folder/"fable.txt").write_text(coach(games,folder,request).strip()+"\n")
    for name in ("astra","fable"):
        print(name,(folder/f"{name}.txt").read_text().strip(),flush=True)
