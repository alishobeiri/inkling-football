"""Check whether an attacker facing our keeper can square the ball to an open onside teammate."""
from math import dist

from tactical_context import lane_gap, xy

M = 54.4


def open_square_pass(s):
    _, carrier = s["possession"]
    ball = xy(s["ball"])
    defenders = [xy(p) for p,on in zip(s["ours"],s["ours_active"]) if on]
    line = min(0,ball[0],sorted(p[0] for p in defenders)[1])
    for shirt,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])):
        if not on or shirt in (0,carrier):
            continue
        position = xy(p)
        distance = dist(ball,position)*M
        if (position[0] < line-.005 or position[0] > ball[0]+4/M or abs(position[1])*M>17
                or not 4<distance<16):
            continue
        if min(dist(position,q)*M for q in defenders) >= 3.25 and lane_gap(ball,position,defenders)*M >= 1.4:
            return True
    return False
