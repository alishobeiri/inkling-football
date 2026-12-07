"""Read a loose ball that could reach an opponent's foot in front of goal."""
from math import dist, hypot

from running_ball import ball_at
from short_pass_projection import projected
from shot_preparation import M, metres
from tactical_context import direction


def opening(memory, tick, state):
    team, last = state["possession"]
    current_score = tuple(state["score"])
    if current_score != memory.get("score") or state["mode"] != "normal":
        memory.clear()
        memory["score"] = current_score
    if state["mode"] != "normal" or current_score[1]:
        return
    if team >= 0:
        memory.update(last=(team,last,tick), offered=False)
        return
    if not state["active"] or memory.get("offered") or tick < memory.get("next", 0):
        return
    ball = metres(state["ball"])
    if not -2 < M+ball[0] < 32 or abs(ball[1]) > 31 or hypot(*metres(state["ball_direction"])) < .28:
        return
    # Height and its observed trend remove balls still rising above any playable touch.
    if state["ball"][2] > 2.8 and state["ball_direction"][2] >= 0:
        return
    previous = memory.get("last")
    for steps in (2,4,6,8):
        point = tuple(v*M for v in ball_at(state,steps))
        if not 0 < M+point[0] <= 18 or abs(point[1]) > 19:
            continue
        candidates = [(dist(projected(state,"theirs",i,steps),point),i)
                      for i,on in enumerate(state["theirs_active"]) if i and on
                      and not (previous and previous[:2] == (1,i) and tick-previous[2] <= 3)]
        if not candidates:
            continue
        gap, receiver = min(candidates)
        if gap > 2:
            continue
        our_gap, nearest = min((dist(projected(state,"ours",i,steps),point),i)
                               for i,on in enumerate(state["ours_active"]) if on)
        if our_gap + 1 < gap:
            continue
        memory.update(offered=True,next=tick+30)
        return dict(receiver=receiver, steps=steps, point=point, their_gap=gap, nearest=nearest, our_gap=our_gap)


def actions(state, usual, warning):
    point = warning["point"]
    actor = state["active"]
    me = projected(state,"ours",actor,2)
    length = max(.01,dist(point,(-M,0)))
    behind = tuple(a+(b-a)*min(2.5,length)/length for a,b in zip(point,(-M,0)))
    return dict(usual=usual, intercept=direction(point,me), screen=direction(behind,me), switch="w")
