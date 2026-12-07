"""Read the corner, the exposed post and the central runners from the defender's current view."""
from math import hypot

from aerial_defense import read_flight
from passing_targets import held_key
from tactical_context import direction, xy


def proposal(s, play, side):
    mx,my=xy(s["ours"][s["active"]])
    bx,by,bz=s["ball"]
    if play=="hold_shape":
        if held_key(s):
            return "x"
        return "R" if "sprint" in s["sticky"] else "5"
    if play=="claim":
        if "keeper_rush" in s["sticky"]:
            return None
        if s["mode"]=="normal" and -.995<bx<-.80 and abs(by)<.24 and bz>.35:
            return "g"
        return None
    target=(-.966,side*.085)
    if play=="mark_runner":
        central=[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on and -.99<p[0]<-.70 and abs(p[1])<.19]
        if central:
            rx,ry=min(central,key=lambda p:hypot(p[0]-mx,p[1]-my))
            target=(max(-.986,rx-.024),ry)
    if s["mode"]=="normal":
        ball=xy(s["ball"])
        if bz>1.0:
            landing,facts=read_flight(s)
            if facts["gap"]<.06 and facts["ticks_to_header"]<4:
                return "s"
            if play=="meet_delivery":
                target=landing
        elif hypot(ball[0]-mx,ball[1]-my)<.055:
            return "s"
    if hypot(target[0]-mx,target[1]-my)<.018:
        return "x" if held_key(s) else "5"
    return direction(target,(mx,my))
