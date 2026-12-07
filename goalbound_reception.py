"""Alert the nearest outfielder before receiving a loose ball travelling toward our goalmouth."""
from math import dist
from tactical_context import xy

GUIDE=("You control one outfielder, @. Our goal is on the left. Read the incoming ball before "
       "the first touch. When you and the ball are travelling toward our goalmouth, prepare an "
       "upfield touch early or clear the ball first time. Every reply is one native button.")


def read(s,cfg):
    active=s["active"]
    if s["mode"]!="normal" or s["possession"][0]!=-1 or not active or not s["ours_active"][active]:
        return None
    bx,by=xy(s["ball"]);vx,vy=xy(s["ball_direction"])
    depth=(1+bx)*54.4
    if not 0<depth<=cfg["depth"] or vx*54.4>-.38 or s["ball"][2]>cfg["height"]:return None
    goal_y=(by+(-1-bx)*vy/vx)*54.4
    if abs(goal_y)>6:return None
    field={n:xy(p) for n,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if n and on}
    gap=dist(field[active],(bx,by))*54.4
    if gap>cfg["reach"] or gap>min(dist(pos,(bx,by))*54.4 for pos in field.values())+.4:return None
    ux,uy=xy(s["ours_direction"][active])
    if ux*54.4>-.12:return None
    return ("air" if s["ball"][2]>1.1 else "ground","9" if by<0 else "3")


def text(height,wide):
    ball="An incoming ball is dropping" if height=="air" else "A loose ball is rolling or bouncing"
    return (f"{ball} toward our goalmouth. @ is the nearest outfielder, running back with the ball. "
            f"6=turn upfield before the first touch | {wide}=angle the touch toward the wing | h=try a first-time clearance")


def messages(game,index):
    cfg=game["features"]["goalbound_reception"]
    readout=read(game["decisions"][index]["state"],cfg)
    if readout is None:return None
    return [dict(role="system",content=cfg["system"]),dict(role="user",content=text(*readout))]
