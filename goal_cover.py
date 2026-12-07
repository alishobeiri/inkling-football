"""Estimate where a defender can get between a nearby shooter and the open side of goal."""
from math import hypot
from tactical_context import direction,xy
from defensive_context import report as defensive_report
from pace_context import report as pace_report


def report(state,previous,config):
    base=pace_report(state,previous,config) if "pace" in config else defensive_report(state,previous,config)
    params=config["goal_cover"]
    if state["mode"]!="normal" or state["active"]==0 or state["possession"][0]==0:return base
    me=xy(state["ours"][state["active"]]);ball=xy(state["ball"])
    if ball[0]>params.get("start_x",-.54) or abs(ball[1])>.43:return base
    gap=hypot(ball[0]-me[0],ball[1]-me[1])
    team,holder=state["possession"];vx,vy=xy(state["ball_direction"])
    if team==-1:
        if vx>-.018 or abs(vy)>.035 or ball[0]>-.67:return base
        future=(max(-.99,ball[0]+vx*5),max(-.63,min(.63,ball[1]+vy*5)))
        return ("Goal-bound ball. "+f"{direction(future,me)}=block flight path | {direction(ball,me)}=chase behind ball")
    keeper=xy(state["ours"][0])
    post=-.060 if keeper[1]>.007 else .060 if keeper[1]<-.007 else -.055 if ball[1]>0 else .055
    dx,dy=-1-ball[0],post-ball[1]
    length=hypot(dx,dy)
    if length<.02:return base
    ux,uy=dx/length,dy/length
    px,py=me[0]-ball[0],me[1]-ball[1]
    along=px*ux+py*uy
    lateral=abs(px*uy-py*ux)
    tvx,tvy=xy(state["theirs_direction"][holder])
    # Meet the shot-line as early as the defender can get there, taking the runner's momentum into account.
    depth=max(.045,min(length*.8,max(along,.4*gap)))
    block=(ball[0]+ux*depth+min(6,gap/.017)*tvx,ball[1]+uy*depth+min(6,gap/.017)*tvy)
    challenge=direction((ball[0]+tvx*3,ball[1]+tvy*3),me);cover=direction(block,me)
    if gap<.07:
        desc="Striker near our goal, close enough to challenge"
    elif along>0 and lateral<.032:
        desc="Striker near our goal, @ already screens the open post"
    else:
        desc="Striker near our goal with a shooting lane"
    options=[(cover,"block the shooting lane"),(challenge,"challenge the ball")]
    if along>0 and lateral<.032 and .035<gap<.15:
        options.append(("x","plant feet in shot lane"))
    if params.get("sprint") and "sprint" not in state["sticky"] and gap>.11:
        options.append(("r","sprint to cover"))
    grouped={}
    for k,v in options:grouped.setdefault(k,[]).append(v)
    return desc+". "+" | ".join(f"{k}={' and '.join(vs)}" for k,vs in grouped.items())
