"""Describe the keeper's coverage of the shot resulting from each keypad heading."""
from math import atan2, cos, hypot, pi, sin

from passing_targets import held_key
from tactical_context import KEYS, xy

GOAL_HALF_WIDTH=3.7/54.4


def placement(s):
    mx,my=xy(s["ours"][s["active"]])
    kx,ky=xy(s["theirs"][0])
    kvx,kvy=xy(s["theirs_direction"][0])
    if mx>=.98 or kx<=mx+.018:
        return None
    bearing=atan2(-my,1-mx)
    crossing=max(.05,min(1,(kx+4*kvx-mx)/(1-mx)))
    keeper_y=ky+4*kvy
    def gap(key):
        angle=KEYS.index(key)*pi/4-bearing
        relative=atan2(sin(angle),cos(angle))/(pi/2)
        relative=max(-1,min(1,relative))
        target=.90*GOAL_HALF_WIDTH*abs(relative)**.7*(1 if relative>0 else -1)
        return abs(my+crossing*(target-my)-keeper_y)
    # Use a forward or diagonal touch so the carrier can still face goal to kick.
    aim=max(("6","3","9"),key=gap)
    current=held_key(s)
    return aim,gap(aim),gap(current) if current in tuple(KEYS) else abs(my*(1-crossing)-keeper_y)


def messages(game,index):
    from player_context import messages_at
    f=game["features"].copy()
    cfg=f.pop("finish_angle")
    base=messages_at(dict(game,features=f),index)
    row=game["decisions"][index]
    s=row["state"];n=s["active"]
    text=base[-1]["content"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n] or "s=shoot at goal" not in text:
        return base
    mx,my=xy(s["ours"][n])
    if mx<cfg.get("start_x",.65) or abs(my)>.31:
        return base
    plan=placement(s)
    if plan is None:return base
    aim,best,now=plan
    pressure=min((hypot(x-mx,y-my) for o,on in zip(s["theirs"],s["theirs_active"]) if on for x,y in [xy(o)]),default=2)
    if pressure<cfg.get("space",.072):
        return base
    if best-now<cfg.get("improvement",.023):
        return base
    previous=game["decisions"][index-1] if index else None
    if previous and previous.get("reply")==aim and previous["state"]["active"]==n:
        return base
    observation=(f"@ has a clear shooting chance and time for one touch. The current shot line goes toward the keeper. "
                 f"{aim}=aim for the exposed side of goal | s=shoot immediately on the current line")
    return [base[0],{"role":"user","content":observation}]
