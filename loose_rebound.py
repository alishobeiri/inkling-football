"""Locate the first loose ball travelling outward after a shot near our goal."""
from math import dist

from running_ball import ball_at
from tactical_context import direction, xy

METRES = 54.4


def release(rows,i):
    if i<1:
        return False
    s,p=rows[i]["state"],rows[i-1]["state"]
    if (s["mode"]!="normal" or p["mode"]!="normal" or s["score"]!=p["score"]
            or s["possession"][0]!=-1 or p["possession"][0]!=-1):
        return False
    x,y=xy(s["ball"])
    vx,vy=xy(s["ball_direction"])
    ux,uy=xy(p["ball_direction"])
    if (not 0<1+x<.32 or abs(y)*METRES>15 or s["ball"][2]>3
            or vx*METRES<.22 or ux*METRES>-.28 or (vx-ux)*METRES<.85):
        return False
    for j in range(i-2,max(-1,i-36),-1):
        z=rows[j]["state"]
        if z["mode"]!="normal" or z["score"]!=s["score"]:
            return False
        if z["possession"][0]!=-1:
            return z["possession"][0]==1
    return False


def chase(s):
    n=s["active"]
    if s["mode"]!="normal" or s["possession"][0]!=-1 or not n:
        return None
    b=xy(s["ball"])
    me=xy(s["ours"][n])
    v=xy(s["ours_direction"][n])
    if dist(me,b)*METRES>30 or b[0]>-.42:
        return None
    rivals=[(xy(p),xy(v),j) for j,(p,v,on) in enumerate(zip(s["theirs"],s["theirs_direction"],s["theirs_active"])) if j and on]
    if not rivals:
        return None
    # Use the first point the defender can plausibly reach along the ball's path.
    choices=[]
    for ticks in (2,4,6,8,10,12):
        point=ball_at(s,ticks)
        gap=dist((me[0]+1.5*v[0],me[1]+1.5*v[1]),point)*METRES
        choices.append((max(0.,gap-.72*ticks)+.1*ticks,ticks,point))
    _,ticks,point=min(choices)
    _,runner,rpos=min((dist(point,(p[0]+min(ticks,5)*u[0],p[1]+min(ticks,5)*u[1])),j,p) for p,u,j in rivals)
    mark=(rpos[0]-.035,rpos[1]*.90)
    def move(dest):
        return "x" if dist(me,dest)*METRES<.85 else direction(dest,me)
    return dict(meet=move(point),cover=move(mark),runner=runner,gap=round(dist(b,me)*METRES,2),
                depth=round((1+b[0])*METRES,2))


def openings(rows, horizon):
    last=-horizon
    for i in range(1,len(rows)-horizon):
        if i-last<horizon or not release(rows,i):
            continue
        info=chase(rows[i]["state"])
        if info:
            yield i,info
            last=i
