"""Visible predictors for the value of a button as two players approach the ball."""
from math import dist,hypot

from first_time_regain_outlet import approach,outlet
from passing_targets import held_key
from short_pass_projection import UNIT,projected
from shot_preparation import metres


def measurements(rows,i,key):
    f=approach(rows,i)
    if not f:
        return
    s=rows[i]["state"];n=s["active"];candidate=outlet(s)
    if not candidate:
        return
    heading,r=candidate;ux,uy=UNIT[heading]
    ball=metres(s["ball"]);me=metres(s["ours"][n]);vx,vy=metres(s["ours_direction"][n])
    bx,by=metres(s["ball_direction"])
    rival=min((j for j,on in enumerate(s["theirs_active"]) if on),key=lambda j:dist(ball,metres(s["theirs"][j])))
    op=metres(s["theirs"][rival]);mx,my=metres(s["theirs_direction"][rival])
    dx,dy=ball[0]-me[0],ball[1]-me[1];ox,oy=op[0]-me[0],op[1]-me[1]
    speed=hypot(vx,vy);gap=hypot(dx,dy)
    received=s["possession"][0]==1
    old=rows[i-1]["state"] if i else s
    oldgap=dist(metres(old["ball"]),metres(old["ours"][n]))
    fv=UNIT.get(key,(ux,uy));signed=1 if ball[1]>=0 else -1
    basic=[gap,oldgap-gap,dx,dy*signed,speed,hypot(bx,by),s["ball"][2],dist(op,ball),
           (vx*dx+vy*dy)/max(.1,gap),hypot(mx-vx,my-vy),ux*dx+uy*dy,ux*ox+uy*oy,
           ux*vx+uy*vy,bx*ux+by*uy,ux*fv[0]+uy*fv[1],f[0],f[1],f[2],
           r["lane"],r["room"],r["gain"],dist(ball,projected(s,"ours",r["shirt"],4)),
           ball[0],abs(ball[1]),s["ours_roles"][n] in (1,2,3)]
    for ticks in (2,5):
        pred=projected(s,"ours",n,ticks);mark=projected(s,"theirs",rival,ticks)
        bb=(ball[0]+ticks*bx,ball[1]+ticks*by)
        basic.extend((dist(pred,bb),dist(mark,bb),dist(pred,mark)))
    flags=[int(received),int("sprint" in s["sticky"]),int(key in ("s","h","l")),int(key=="r"),int(key==held_key(s))]
    return [round(float(x),4) for x in (*flags,*basic,*[value*flag for flag in flags[:2] for value in basic])]


def recommendation(rows,i,key,models):
    x=measurements(rows,i,key)
    if x is None:
        return
    selected=None
    for action,m in models["actions"].items():
        if action==key or (action=="R" and "sprint" not in rows[i]["state"]["sticky"]):
            continue
        value=m["bias"]+sum(w*min(3,max(-3,(v-a)/b)) for w,v,a,b in zip(m["weights"],x,m["mean"],m["scale"],strict=True))
        if value>=models["minimum"] and (selected is None or value>selected[1]):
            selected=(action,value)
    return selected
