"""Describe a challenged pass using observations available before the next button."""
from math import dist, hypot

from shot_preparation import metres


def challenged(rows, i):
    state = rows[i]["state"]
    shirt = state["active"]
    if not shirt or state["mode"] != "normal" or state["possession"][0] == 0:
        return
    ball = metres(state["ball"])
    player = metres(state["ours"][shirt])
    distance = dist(ball, player)
    if ball[0] >= 0 or distance > 7 or state["ball"][2] > 2:
        return
    # An opposing possession must separate the button request and the current decision.
    first_rival = i if state["possession"][0] == 1 else None
    for j in range(i-1, max(-1, i-26), -1):
        prior = rows[j]["state"]
        if prior["mode"] != "normal" or prior["score"] != state["score"] or prior["active"] != shirt:
            return
        button = rows[j]["reply"]
        if button in ("p", "l", "h", "s"):
            if button == "s" or prior["possession"] != [0, shirt] or prior["ball"][0] >= 0 or first_rival is None:
                return
            if any(row["state"]["possession"][0] == 0 for row in rows[first_rival+1:i]):
                return
            break
        if prior["possession"][0] == 1:
            first_rival = j
    else:
        return
    ball_motion = metres(state["ball_direction"])
    motion = metres(state["ours_direction"][shirt])
    dx, dy = (ball[0]-player[0])/max(distance, .01), (ball[1]-player[1])/max(distance, .01)
    last = rows[i-1]["state"]
    last_distance = dist(metres(last["ball"]), metres(last["ours"][shirt]))
    start_distance = dist(metres(prior["ball"]), metres(prior["ours"][shirt]))
    rival_gap = min(dist(ball, metres(p)) for p, on in zip(state["theirs"],state["theirs_active"]) if on)
    features = [
        distance, distance**2, last_distance-distance, start_distance,
        i-j, i-first_rival, first_rival-j, state["ball"][2],
        hypot(*ball_motion), hypot(*motion), motion[0]*dx+motion[1]*dy,
        ball_motion[0]*dx+ball_motion[1]*dy, abs(ball_motion[0]*dy-ball_motion[1]*dx),
        rival_gap, state["possession"][0] == -1, button == "p", button == "h",
        prior["ball"][2], max(0., i-j-8), max(0., distance-2),
    ]
    return j, features
