"""Predict the next controlled shirt after a native switch using only the current pitch and past buttons."""
from math import hypot
import numpy as np
from tactical_context import xy


def encode(s,history):
    bx,by=xy(s["ball"]);side,owner=s["possession"]
    assert side==1
    vx,vy=xy(s["ball_direction"])
    cx,cy=xy(s["theirs"][owner]);ux,uy=xy(s["theirs_direction"][owner])
    active=s["active"];mx,my=xy(s["ours"][active]);sign=1 if by>=0 else -1
    positions=[xy(p) for p in s["ours"]]
    available=np.array(s["ours_active"],dtype=bool)
    others=[i for i in range(1,len(positions)) if available[i] and i!=active]
    near=min(others,key=lambda i:hypot(positions[i][0]-bx,positions[i][1]-by))
    # Approximate the engine's defensive focus. The actual backend designation is unobserved.
    tx=.4*(cx+bx+vx)-.059+.2*mx
    ty=.32*(cy+by+vy)+.2*my
    other_gap=min(hypot(positions[i][0]-tx,positions[i][1]-ty) for i in others)
    goal_opp=hypot(1+cx+5*ux,cy+5*uy)
    recent=[r for r in history if r["state"]["score"]==s["score"] and r["state"]["mode"]=="normal"]
    taps=[r for r in recent if r.get("reply")=="w"]
    dt=s["steps_left"]
    age=min(14,taps[-1]["state"]["steps_left"]-dt) if taps else 14
    previous=taps[-1]["state"]["active"] if taps else -1
    context=[bx,by*sign,vx*20,vy*20*sign,ux*20,uy*20*sign,mx-bx,(my-by)*sign,
             hypot(mx-bx,my-by),other_gap,1+cx,age/14,len(taps)/4]
    data=[]
    for i,(x,y) in enumerate(positions):
        dx,dy=xy(s["ours_direction"][i]);role=s["ours_roles"][i]
        gap=hypot(x-tx,y-ty)
        goal_diff=hypot(1+x+5*dx,y+5*dy)-goal_opp
        data.append([*context,x-bx,(y-by)*sign,x-tx,(y-ty)*sign,x-mx,(y-my)*sign,
                     dx*20,dy*20*sign,hypot(x-bx,y-by),gap,gap-other_gap,goal_diff,
                     i==active,i==previous,i==near,i==0,role in (1,2,3),role in (4,5,6,7,8)])
    return np.asarray(data,dtype=np.float32),available
