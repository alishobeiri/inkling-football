"""Show acceleration and ball-control choices only when the current movement already points to the intercept."""
from math import hypot
from tactical_context import direction,xy
from player_context import ACTIONS,ACTION_KEYS
from set_piece_context import report as passing_report
from defensive_context import report as pressing_report


def report(state, previous, features):
    cfg=features["recovery"]
    base=pressing_report(state,previous,features) if "defending" in features else passing_report(state,features)
    if state["mode"]!="normal" or state["active"]==0:return base
    b=xy(state["ball"]);m=xy(state["ours"][state["active"]]);t,o=state["possession"]
    if t==0:
        if "sprint" in state["sticky"] and o==state["active"] and m[0]<cfg.get("release_x",.52):
            return ("Our player controls the ball under pressure after sprinting. Release sprint to settle the next touch. "
                    "R=release sprint | 5=keep sprinting") if any(
                      hypot(x-m[0],y-m[1])<cfg.get("pressure",.13) for i,p in enumerate(state["theirs"])
                      if state["theirs_active"][i] for x,y in [xy(p)]) else base
        return base
    if "sprint" in state["sticky"] or state["active_tired"]>.8 or b[0]>cfg.get("press_x",.10):
        return base
    gap=hypot(b[0]-m[0],b[1]-m[1])
    if gap<cfg.get("gap",.10):return base
    vel=xy(state["theirs_direction"][o]) if t==1 else xy(state["ball_direction"])
    if not (t==1 or cfg.get("loose") and vel[0]<-.005):return base
    if cfg.get("beaten") and m[0]<b[0]-.01:return base
    delay=min(8,gap/.016)
    target=direction((b[0]+delay*vel[0],b[1]+delay*vel[1]),m)
    held=next((k for k,a in zip(ACTION_KEYS[1:9],ACTIONS[1:9]) if a in state["sticky"]),None)
    if held!=target:return base
    return "Ball FAR. Sprint is OFF. @ is ALIGNED with the intercept. Select the acceleration key. r=start sprint | 5=continue jogging"
