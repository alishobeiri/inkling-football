"""Estimate which teammate a directional pass will select using visible player movement."""
from math import acos, cos, hypot, pi, sin
from player_context import ACTIONS, ACTION_KEYS
from tactical_context import KEYS, xy


def held_key(state):
    return next((k for k,a in zip(ACTION_KEYS[1:9], ACTIONS[1:9]) if a in state["sticky"]), None)


def receivers(state, previous):
    n = state["active"]
    mx, my = xy(state["ours"][n])
    targets = []
    for i,p in enumerate(state["ours"]):
        if i == n or not state["ours_active"][i]:
            continue
        x,y = xy(p)
        if previous:
            ox,oy = xy(previous["ours"][i])
            ticks = max(1, previous["steps_left"] - state["steps_left"])
            lead = min(7, 7 * min(1, .3 + hypot(x-mx,y-my)*54.4*.05)**.7)
            x += (x-ox)*lead/ticks
            y += (y-oy)*lead/ticks
        targets.append((i,x,y))
    return mx,my,targets


def receiver_on_heading(mx,my,targets,key,power_distance):
    angle = KEYS.index(key)*pi/4
    ux,uy = cos(angle),sin(angle)
    def rating(target):
        _,x,y = target
        dx,dy = x-mx,y-my
        length = max(.001,hypot(dx,dy))
        angular = acos(max(-1,min(1,(dx*ux+dy*uy)/length)))/pi
        separation = hypot(dx-ux*power_distance, dy-uy*power_distance)
        return angular + .8*min(1,separation*54.4/70)**.8
    return min(targets,key=rating)
