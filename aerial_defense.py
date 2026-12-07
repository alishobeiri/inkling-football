"""Read the projected landing point of an unclaimed high ball in our penalty area."""
from math import hypot, sqrt

from tactical_context import Y_SCALE, direction, xy


def incoming(s):
    bx, by, height = s["ball"]
    return (s["mode"] == "normal" and s["active"] != 0 and s["possession"][0] == -1
            and -.99 < bx < -.67 and abs(by) < .30 and height > 1.1)


def read_flight(s):
    bx, by, height = s["ball"]
    vx, vy, vz = s["ball_direction"]
    # Approximate flight to head height. The engine advances 0.1 s per observation.
    gravity = .0981
    dt = (vz + sqrt(max(0, vz*vz + 2*gravity*(height-1.65)))) / gravity
    dt = max(0, min(20, dt))
    tx = max(-1, min(1, bx+dt*vx))
    ty = max(-.42, min(.42, by+dt*vy)) * Y_SCALE
    mx, my = xy(s["ours"][s["active"]])
    opponents = [xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    their_gap = min(hypot(x-tx, y-ty) for x,y in opponents)
    facts = dict(height=height, rising=vz>0, ticks_to_header=dt, gap=hypot(mx-tx,my-ty),
                 opponent_gap=their_gap, goal_distance=1+tx, width=abs(ty), cross_speed=abs(vy))
    return (tx, ty), facts


def button(s, play):
    target, facts = read_flight(s)
    if play.startswith("early_"):
        return "s" if play.endswith("shot") else "h"
    x, y = xy(s["ours"][s["active"]])
    if facts["gap"] < .055 and facts["ticks_to_header"] < 4:
        return "s" if play.endswith("shot") else "h"
    tx, ty = target
    if play.startswith("cover_"):
        tx = max(-.995, tx-.035)
    return direction((tx,ty), (x,y))
