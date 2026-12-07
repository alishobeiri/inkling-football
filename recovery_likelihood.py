"""Describe the first own touch in physical coordinates, relative to the ball and the nearest rival."""
from math import dist,exp,hypot
from offside_attempt import log_odds
from tactical_context import xy

M=54.4

def measurements(s,f):
    n=s["active"];r=f["rival"]
    b=xy(s["ball"]);m=xy(s["ours"][n]);a=xy(s["theirs"][r])
    bm=xy(s["ball_direction"]);mv=xy(s["ours_direction"][n]);av=xy(s["theirs_direction"][r])
    flip=1 if b[1]>=0 else -1
    near=sorted(dist(xy(p),b)*M for j,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])) if on and j!=r)
    support=[xy(p) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if on and j not in (0,n)]
    body_ball=((b[0]-m[0])*M,(b[1]-m[1])*M)
    toward=(body_ball[0]*mv[0]+body_ball[1]*mv[1])/max(.0001,hypot(*mv))
    v=[f["depth"],f["width"],s["ball"][2],s["ball_direction"][2],min(12,f["loose_ticks"]),f["gap"],
       body_ball[0],body_ball[1]*flip,(a[0]-b[0])*M,(a[1]-b[1])*M,toward,
       *(v*M for v in (mv[0],mv[1]*flip,av[0],av[1]*flip,bm[0],bm[1]*flip)),
       dist(bm,mv)*M,dist(bm,av)*M,dist(av,mv)*M,near[0] if near else 99,
       min((dist(b,p)*M for p in support),default=99),sum(p[0]<b[0] and abs(p[1]-b[1])*M<12 for p in support)]
    for t in (2,5):
        future_ball=tuple(x+t*y for x,y in zip(b,bm))
        us=dist(future_ball,tuple(x+t*y for x,y in zip(m,mv)))*M
        them=dist(future_ball,tuple(x+t*y for x,y in zip(a,av)))*M
        v.extend([us,them,us-them])
    return [round(float(x),4) for x in v]

def secure_probability(s,f,model):
    return 1/(1+exp(-log_odds(measurements(s,f),model)))
