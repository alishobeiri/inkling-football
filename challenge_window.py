"""Expose a slide or a standing challenge when a defender can reach the ball outside our box."""
from math import hypot

from passing_targets import held_key
from tactical_context import direction, KEYS, xy


def report(s, cfg):
    side, owner = s["possession"]
    active = s["active"]
    if side != 1 or active == 0 or s["mode"] != "normal" or s["active_booked"]:
        return None
    bx,by = xy(s["ball"])
    if not cfg.get("from_x",-.68) <= bx <= cfg.get("to_x",0):
        return None
    mx,my = xy(s["ours"][active])
    ox,oy = xy(s["theirs"][owner])
    dx,dy = bx-mx,by-my
    if hypot(dx,dy) > cfg.get("reach",.063) or mx > ox+.018:
        return None
    held=held_key(s)
    aim=direction((bx,by),(mx,my))
    if not held or held not in KEYS or aim not in KEYS:
        return None
    turn=abs(KEYS.index(held)-KEYS.index(aim))
    if min(turn,8-turn)>1:
        return None
    if cfg.get("exposed"):
        # Only call the ball exposed when it is closer to @ than the carrier's feet.
        if hypot(dx,dy)+.004 >= hypot(ox-mx,oy-my):
            return None
    safe="5=stay on the standing challenge" if "pressure" in s["sticky"] else "c=use standing pressure"
    return f"@ is facing the ball within sliding distance, shoulder-to-shoulder or goal-side outside our box. t=slide at the ball now | {safe}"
