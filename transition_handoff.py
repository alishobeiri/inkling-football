"""Explain the effect of an already-held sprint at the beginning of an opponent possession."""
from math import dist

from concession_risk import messages as ranked
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from tactical_context import direction, xy
from turnover_steps import VECTORS, component, recent_loss

GUIDE = ("You control @. We have lost the ball. Sprint is already on. A direction button turns "
         "the player while sprint stays on. If a teammate can reach the carrier first, recover "
         "toward the inside lane or request a change of defender. The game chooses the shirt. "
         "Choose one displayed button.")


def briefing(game, index):
    rows = game["decisions"]
    state = rows[index]["state"]
    shirt = state["active"]
    if (not shirt or state["mode"] != "normal" or state["possession"][0] != 1
            or "sprint" not in state["sticky"] or not recent_loss(rows, index)):
        return None
    ball = xy(state["ball"])
    me = xy(state["ours"][shirt])
    held = held_key(state)
    if (held is None or component(VECTORS[held], me, ball) >= -.25
            or component(xy(state["ours_direction"][shirt]), me, ball) * 54.4 >= -.05):
        return None
    distance = dist(me, ball) * 54.4
    closer = min((dist(xy(p), ball) * 54.4 for j, p in enumerate(state["ours"])
                  if j not in (0, shirt) and state["ours_active"][j]), default=100.)
    if not 4 <= distance <= 26 or closer + 2 >= distance:
        return None
    original = ranked(game, index)[-1]["content"].split("preference is ")[1][0]
    if original not in ("5", "r", held):
        return None
    # Cover the carrier-to-goal lane at our current depth, or 4 m behind the ball when chasing.
    bx, by = ball
    fraction = min(1., max(.074, min(.32, bx - me[0])) / max(.001, dist(ball, (-1, 0))))
    target = (bx - (1 + bx) * fraction, by * (1 - fraction))
    turn = direction(target, me)
    if turn in ("5", held):
        return None
    keys = ["5", turn]
    labels = ["5=continue sprinting on your current heading",
              f"{turn}=turn {KEY_TO_ACTION[turn].replace('_', ' ')} to cover inside"]
    if game["features"]["transition_handoff"]["switch"]:
        # One request per opening leaves time for the game's automatic selection to take effect.
        if not any(r.get("reply") == "w" for r in rows[max(0, index-8):index]):
            keys.append("w")
            labels.append("w=request a defensive switch")
    return ("Turnover. Sprint is held and @ is running away from the ball. A teammate is closer. "
            + " | ".join(labels), keys)


def messages(game, index):
    cue = briefing(game, index)
    if cue:
        return [dict(role="system", content=game["features"]["transition_handoff"]["system"]),
                dict(role="user", content=cue[0])]
