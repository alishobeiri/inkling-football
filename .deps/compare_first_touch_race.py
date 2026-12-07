"""Test the outlet-direction prompt specifically when the projected ball is ours to reach first."""
import json
import shutil
import sys
from compare_clean_defenses import frozen_json
from compare_regain_first_headings import OUT as PRIOR,player,run
from match_store import save

OUT=PRIOR/"arrival-race"
SEEDS={"development":list(range(17685,17705)),"confirmation":list(range(17705,17725))}


def policy(mode):
    if mode!="race":return player(mode)
    original=player("outlet")
    dest=OUT/"player";dest.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((original/"features.json").read_text())
    cfg["passing_target_comparison"]["arrival_race"]=True
    frozen_json(dest/"features.json",cfg)
    for n in ("tactics.txt","sampler-checkpoint.txt"):
        if not (dest/n).is_file():shutil.copyfile(original/n,dest/n)
        assert (dest/n).read_bytes()==(original/n).read_bytes()
    return dest


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,method="Freeze the variant before opening the new fixtures. Compare the incumbent, broad outlet cue and the same cue limited to the controlled player being closer than every opponent to the projected ball in 0.2 seconds. Display those two distances. Sampled replay outcomes suggested distinct benefits and harms across this boundary. Use the same fresh 20 full medium seeds for all three. Repeat the race-limited winner against the incumbent on a second unused set if it passes the established joint wins, clean wins, goals conceded and scoring rule and has at least as many clean wins and no more concessions than the broader cue. Then try the official medium gate."))
    if sys.argv[1:2]==["design"]:policy("race")
    else:
        best=run("development",("usual","outlet","race"),OUT,SEEDS,policy)
        scores=json.loads((OUT/"development.json").read_text())["scores"];a=scores["race"];b=scores["outlet"]
        if best=="race" and a["clean_wins"]>=b["clean_wins"] and a["goals_against"]<=b["goals_against"] and run("confirmation",("usual","race"),OUT,SEEDS,policy):
            from qualify_defensive_trials import qualification
            from qualify_inkling import twenty_clean_wins
            p,result=qualification(OUT/"confirmation/race","medium")
            save(OUT/"qualification.json",dict(path=str(p),result=result))
            if result["passed"] and twenty_clean_wins(result["scores"]):
                p,h=qualification(p,"hard");save(OUT/"hard-qualification.json",dict(path=str(p),result=h))
