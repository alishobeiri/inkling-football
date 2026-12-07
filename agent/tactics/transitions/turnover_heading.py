"""Compare the two available movement directions just after a contested defensive turnover."""
from math import cos, dist, hypot, pi, sin

from tactical_context import KEYS, xy


def after_loss(rows, i):
    if not i:
        return None
    s=rows[i]["state"]
    prior=rows[i-1]["state"]
    side,_=s["possession"]
    n=prior["active"]
    if (not s["active"] or not n or s["mode"]!="normal" or prior["mode"]!="normal" or
        side==0 or prior["possession"]!=[0,n] or s["score"]!=prior["score"] or
        not -1<s["ball"][0]<0 or abs(s["ball"][1])>.42 or s["ball"][2]>1.5):
        return None
    near=min(dist(xy(s["ball"]),xy(p))*54.4 for p,on in zip(s["theirs"],s["theirs_active"]) if on)
    return near if near<=3.5 else None


def margin(s,base,other):
    def metres(p):
        return p[0]*54.4, p[1]*83.6
    n=s["active"]
    side,opponent=s["possession"]
    me=metres(s["ours"][n])
    u,v=metres(s["ours_direction"][n])
    x,y=metres(s["ball"])
    dx,dy=metres(s["theirs_direction"][opponent] if side==1 else s["ball_direction"])
    h=3
    ball=(x+h*dx,y+h*dy)
    origin=me[0]+2*u,me[1]+2*v
    g=hypot(ball[0]+54.4,ball[1])
    screen=ball[0]-(ball[0]+54.4)*2/max(g,.01),ball[1]-ball[1]*2/max(g,.01)
    def project(key):
        a=KEYS.index(key)*pi/4
        return origin[0]+cos(a),origin[1]+sin(a)
    direct=dist(project(base),ball)-dist(project(other),ball)
    covered=dist(project(base),screen)-dist(project(other),screen)
    return dict(gap=dist(origin,ball),direct_gain=direct,screen_gain=covered)


def route(f,mode):
    if mode=="win_ball":
        return f["gap"]<=6 and f["direct_gain"]>=.55
    if mode=="stay_goal_side":
        return f["gap"]<=9 and f["screen_gain"]>=.55 and f["direct_gain"]>=-.15
    raise ValueError(mode)


def messages(game,index):
    from phase_controls import keys_for,options
    from player_context import KEY_TO_ACTION,messages_at
    from sampling_protocol import displayed_keys
    rows=game["decisions"]
    if after_loss(rows,index) is None:
        return None
    features=game["features"].copy()
    cfg=features.pop("turnover_heading")
    ordinary=messages_at(dict(game,features=features),index)[1]["content"]
    if "preference is " not in ordinary:
        return None
    keys=list(displayed_keys(ordinary,keys_for(*options(features))))
    if len(keys)!=2 or any(k not in KEYS for k in keys):
        return None
    first,second=keys
    s=rows[index]["state"]
    if not route(margin(s,first,second),cfg["rule"]):
        return None
    phase="The ball is loose." if s["possession"][0]<0 else "Their player has taken the ball."
    buttons={first:KEY_TO_ACTION[first].replace("_"," ")+" along the usual route",
             second:KEY_TO_ACTION[second].replace("_"," ")+" toward the projected next touch"}
    prompt=(f"We just lost control in our half. {phase} In three ticks the ball should be within "
            "six metres of @. Your current momentum is included. "+
            " | ".join(f"{k}={buttons[k]}" for k in sorted(buttons)))
    return [dict(role="system",content=cfg["system"]),dict(role="user",content=prompt)]
