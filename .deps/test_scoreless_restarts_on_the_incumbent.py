"""Isolate the scoreless delivery prompt from the sprint change that failed fresh confirmation."""
from pathlib import Path

from choose_a_driven_free_kick import CONFIG,model,pick_plan,proposal
from compare_clean_defenses import frozen_json
from hard_evals import check,read,signature


NAME="incumbent-scoreless-delivery"


def reconsider(game,t,original,choose):
    s=game["decisions"][t]["state"]
    if original!="h" or s["score"]!=[0,0]:
        return original
    cue=proposal(game["decisions"],t,original,model())
    if not cue:
        return original
    picked,votes=pick_plan(cue,choose)
    game.setdefault("driven_restart_choices",[]).append(dict(tick=t,original=original,key=picked,votes=votes,
        forward=cue["forward"],outlet=cue["outlet"]))
    return picked


def profile():
    return dict(coach=signature(Path(__file__)),delivery=signature(Path(proposal.__code__.co_filename)),
                estimates=signature(CONFIG),score=[0,0])


def main():
    from play_defensive_context_through_full_time import main as play,study
    result=read(study("reassess-duel-speed-confirmation")/"scorecard.json")
    check(not result["passed"],"Expected a completed sprint confirmation")
    check(read(study("restart-while-scoreless")/"against-sprint-player.json")["passed"],
          "Expected a public scoreless restart improvement")
    dest=study(NAME)
    dest.mkdir(exist_ok=True)
    frozen_json(dest/"paired-plan.json",dict(profile=profile(),method="Apply only the three-way delivery prompt at "
        "0–0 to the retained incumbent. Omit the experimental sprint reassessment. Every offer, vote, native "
        "kick and subsequent control uses the same history as the playing policy. Score all forty public full "
        "games and proceed to the sixty separate games on a pass. A qualifying player then receives forty "
        "exclusively reserved fresh kickoffs before the independent reliability check."))
    for suffix in ("","-archive","-confirmation"):
        key=NAME+suffix
        play(key)
        if not read(study(key)/"scorecard.json")["passed"]:
            break


if __name__=="__main__":
    main()
