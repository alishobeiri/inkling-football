"""Offer a defensive handoff only when the forecast next shirt can reach the play."""
from math import dist

from midfield_screen import MIDFIELD
from opponent_receiver import probabilities, weights
from player_context import ROLES
from switch_forecast import encode
from tactical_context import xy
from transition_handoff import briefing as opening

GUIDE = ("You control @. Sprint and movement stay held when possession changes. "
         "The game chooses who receives a switch. Read the forecast and decide whether to "
         "keep your run or hand off to the closer player. Keep the back line covered.")


def briefing(game, index):
    cfg = game["features"]["reachable_handoff"]
    cue = opening(dict(game,features=dict(game["features"],transition_handoff={"switch": True})),index)
    if not cue or "w" not in cue[1]:
        return None
    rows = game["decisions"]
    s = rows[index]["state"]
    inputs, mask = encode(s, rows[max(0,index-12):index])
    odds = probabilities(inputs,mask,weights(cfg["path"],cfg["sha256"]))
    target = int(odds.argmax())
    if target in (0,s["active"]) or odds[target] < .72:
        return None
    role = s["ours_roles"][target]
    run = xy(s["ours_direction"][target])
    position = xy(s["ours"][target])
    ball = xy(s["ball"])
    carrier = xy(s["theirs_direction"][s["possession"][1]])
    gap = min(dist((position[0]+t*run[0],position[1]+t*run[1]),
                   (ball[0]+t*carrier[0],ball[1]+t*carrier[1])) for t in range(5))*54.4
    if cfg["mode"] == "midfield":
        if role not in MIDFIELD or gap > 9:
            return None
    elif gap > 5:
        return None
    if gap+2 >= dist(xy(s["ours"][s["active"]]),ball)*54.4:
        return None
    place = "within tackling distance" if gap <= 3 else "within five metres" if gap <= 5 else "within nine metres"
    return (f"We lost possession. @ is sprinting away. A switch likely selects #{target} ({ROLES[role]}), "
            f"projected {place} of the carrier. 5=continue the current run | w=request the switch", ("5","w"))


def messages(game, index):
    cue = briefing(game,index)
    if cue:
        return [dict(role="system",content=game["features"]["reachable_handoff"]["system"]),
                dict(role="user",content=cue[0])]
