"""Offer box-entry cover unless a close duel already gives Inkling a speed decision this tick."""
from defend_the_ball_carrier_at_the_box import opening
from reassess_speed_after_braking import reconsider as speed
from shadow_the_run_into_our_box import reconsider as shadow


def reconsider(game,t,usual,choose):
    reviewed=False
    def choose_speed(messages):
        nonlocal reviewed
        reviewed=True
        return choose(messages)
    choice=speed(game,t,usual,choose_speed)
    if reviewed:
        # Advance the carrier history even if the close duel took priority.
        opening(game.setdefault("box_entry_memory",{}),t,game["decisions"][t]["state"])
        return choice
    choice=shadow(game,t,usual,choose)
    if choice!=usual:
        game.setdefault("added_box_cover",[]).append(dict(tick=t,original=usual,key=choice))
    return choice
