"""Restrict the stranded-player switch offer to a loose ball travelling toward our half."""
from pathlib import Path

from compare_box_cover_on_the_sprint_player import compare
from compare_clean_defenses import frozen_json
from hard_evals import check,read,signature
from reassess_speed_after_braking import reconsider as speed
from switch_when_the_ball_bypasses_the_forward import opening,reconsider as unrestricted


def reconsider(game,t,usual,choose):
    s=game["decisions"][t]["state"]
    if s["possession"][0]==-1:
        return unrestricted(game,t,usual,choose)
    key=speed(game,t,usual,choose)
    # Keep the original observation counter and cooldown even if the ball is already controlled.
    opening(game.setdefault("bypassed_memory",{}),t,s,key)
    return key


def main():
    from play_defensive_context_through_full_time import main as play,settings,study
    parent=study("switch-upfield-player")
    old=read(parent/"against-sprint-player.json")
    check(not old["passed"] and old["totals"]["challenger"]["goals_for"]>old["totals"]["current"]["goals_for"],
          "Expected the completed unrestricted comparison")
    dest=study("switch-for-loose-ball")
    dest.mkdir(exist_ok=True)
    frozen_json(dest/"paired-plan.json",dict(code=signature(Path(__file__)),policy=settings("switch-for-loose-ball"),
        unrestricted=signature(parent/"against-sprint-player.json"),method="Repeat the upfield-switch trial "
        "with identical prompts and timings. Only offer the switch while the ball is loose and moving toward "
        "our goal. This subset was suggested by the unrestricted public matches. Compare every seed with the "
        "sprint player and the original incumbent. Require both full-match gates on public and archived fixtures."))
    for group,suffix in (("public",""),("archived","-archive")):
        key="switch-for-loose-ball"+suffix
        play(key)
        better=compare(group,"reassess-duel-speed"+suffix,key,"bypassed_choices")
        if not better or not read(study(key)/"scorecard.json")["passed"]:
            break


if __name__=="__main__":
    main()
