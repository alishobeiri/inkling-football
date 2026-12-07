"""Describe the runners and passing lanes around the ball at the instant Inkling acts."""
from math import hypot

import numpy as np

from demonstration_context import SCALE, measurements
from demonstration_scout import SCOUT_RULES, eligible, scores, weights
from player_context import ACTION_KEYS, KEY_TO_ACTION
from tactical_context import lane_gap, xy


def observe(s,history):
    f=measurements(s,history)
    bx,by=xy(s["ball"]);vx,vy=xy(s["ball_direction"])
    n=s["active"];mx,my=xy(s["ours"][n])
    def put(name,value):
        f[name]=round(value*SCALE,2)
    for side,team,vel,available in (("our","ours","ours_direction","ours_active"),
                                    ("their","theirs","theirs_direction","theirs_active")):
        people=[(xy(pos),xy(s[vel][i]),i) for i,pos in enumerate(s[team])
                if i and s[available][i] and not (side=="our" and i==n)]
        rivals=[xy(p) for p,on in zip(s["theirs" if side=="our" else "ours"],
                s["theirs_active" if side=="our" else "ours_active"]) if on]
        # Local opponents or teammates around the ball determine who can receive the next touch.
        people.sort(key=lambda person:hypot(person[0][0]-bx,person[0][1]-by))
        for rank,((x,y),(dx,dy),_) in enumerate(people[:4],1):
            prefix=f"{side} runner {rank} "
            for field,value in (("ahead of ball",x-bx),("below ball",y-by),("forward speed",dx),
                                ("downward speed",dy),("marking distance",min(hypot(ox-x,oy-y) for ox,oy in rivals)),
                                ("lane clearance",min(.40,lane_gap((bx,by),(x,y),rivals)))):
                put(prefix+field,value)
        for lead in (4,12):
            tx,ty=bx+vx*lead,by+vy*lead
            closest=min(hypot(x+min(lead,5)*dx-tx,y+min(lead,5)*dy-ty) for (x,y),(dx,dy),_ in people)
            put(f"{side} best interception gap in {lead} ticks",closest)
    for name,team in (("our","ours"),("their","theirs")):
        x,y=xy(s[team][0])
        put(name+" keeper ahead of ball",x-bx)
        put(name+" keeper below ball",y-by)
    their_x=sorted(p[0] for i,p in enumerate(s["theirs"]) if s["theirs_active"][i])
    our_x=sorted(p[0] for i,p in enumerate(s["ours"]) if s["ours_active"][i])
    put("space behind their defensive line",1-their_x[-2])
    put("ball beyond our defensive line",our_x[1]-bx)
    for team,owner_label,speed_key in ((0,"our carrier","ours_direction"),(1,"their carrier","theirs_direction")):
        owns=s["possession"][0]==team
        dx,dy=xy(s[speed_key][s["possession"][1]]) if owns else (0.,0.)
        put(owner_label+" forward speed",dx)
        put(owner_label+" downward speed",dy)
    f["ball vertical speed"]=round(s["ball_direction"][2],3)
    role=s["ours_roles"][n]
    f["@ centre back"]=role==1; f["@ wide back"]=role in (2,3);f["@ striker"]=role==9
    for age in (1,2):
        k=history[-age].get("reply","") if len(history)>=age and history[-age]["state"]["score"]==s["score"] else ""
        f[f"previous {age} forward intent"]=int(k in ("9","6","3"))-int(k in ("7","4","1"))
        f[f"previous {age} downward intent"]=int(k in ("1","2","3"))-int(k in ("7","8","9"))
        for button in ("r","5","s","h","l","p"):
            f[f"previous {age} key {button}"]=k==button
    return f


def report(phase,first,second,ball_x,relative_ball,ball_gap,goal_gap,pressure):
    if phase=="our carrier":
        situation=("Within 16 m of goal" if goal_gap<=16 else "Outside 16 m")
        situation+=(", marker within 4 m" if pressure<=4 else ", space to play")
    elif phase in ("their carrier","loose ball"):
        situation="Ball in our half" if ball_x<0 else "Ball in their half"
        situation+=(", within 5 m of @" if ball_gap<=5 else ", @ is goal-side" if relative_ball>=0 else ", @ is chasing back")
    else:
        situation="Ball in our half" if ball_x<0 else "Ball in their half"
    return (f"{phase.capitalize()}. {situation}. The nearby runners' positions and movement favour "
            f"{first}={KEY_TO_ACTION[first].replace('_',' ')}. Second option {second}={KEY_TO_ACTION[second].replace('_',' ')}.")


def messages(game,index):
    rows=game["decisions"];s=rows[index]["state"]
    cfg=game["features"]["demonstration_scout"]
    scope=cfg.get("scope","all")
    if not eligible(s,scope):
        from player_context import messages_at
        features=game["features"].copy()
        del features["demonstration_scout"]
        return messages_at(dict(game,features=features),index)
    params=weights(cfg["path"],cfg["sha256"])
    f=observe(s,rows[max(0,index-4):index])
    logits=scores(f,params)
    first,second=[ACTION_KEYS[i] for i in np.argsort(-logits)[:2]]
    phase=("restart" if s["mode"]!="normal" else "our carrier" if s["possession"]==[0,s["active"]] else
           "their carrier" if s["possession"][0]==1 else "loose ball" if s["possession"][0]==-1 else "support")
    text=report(phase,first,second,f["ball upfield from centre"],f["ball ahead of @"],f["distance from @ to ball"],
                f["distance to their goal"],f["nearest defender distance"])
    system=game["system_prompt"]+("\n"+SCOUT_RULES if scope!="all" else "")
    return [{"role":"system","content":system},{"role":"user","content":text}]
