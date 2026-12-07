"""Predict the next intercept direction from players and ball visible at decision time."""
from math import hypot
import numpy as np
from tactical_context import direction,xy

def features(s,mirror=1):
    n=s["active"];t,h=s["possession"];mx,my=xy(s["ours"][n]);bx,by=xy(s["ball"])
    vx,vy=xy(s["ball_direction"])
    f=[mx,my*mirror,bx,by*mirror,bx-mx,(by-my)*mirror,hypot(bx-mx,by-my),vx,vy*mirror,s["ball"][2],
       s["ball_direction"][2],t,int(n==0),int("sprint" in s["sticky"])]
    directions=s["theirs_direction"]
    if t==1:
        hx,hy=xy(s["theirs"][h]);hvx,hvy=xy(directions[h])
        f.extend([hx-bx,(hy-by)*mirror,hvx,hvy*mirror])
    else:f.extend([0,0,0,0])
    for side,players in (("ours",s["ours"]),("theirs",s["theirs"])):
        near=[]
        for i,p in enumerate(players):
            if not s[side+"_active"][i]:continue
            x,y=xy(p);v=xy(directions[i]) if side=="theirs" else (0,0)
            near.append((hypot(x-bx,y-by),x-bx,(y-by)*mirror,v[0],v[1]*mirror))
        near.sort()
        for item in (near+[(2,0,0,0,0)]*4)[:4]:
            f.extend(item)
    return f

def baseline_target(s):
    me=xy(s["ours"][s["active"]]);b=xy(s["ball"])
    t,h=s["possession"]
    v=xy(s["theirs_direction"][h]) if t==1 else xy(s["ball_direction"])
    lead=min(12,max(1,int(hypot(me[0]-b[0],me[1]-b[1])/.017)))
    return direction((max(-.99,min(.99,b[0]+v[0]*lead)),max(-.63,min(.63,b[1]+v[1]*lead))),me)

def outcome_target(rows,i):
    cur=rows[i];s=cur["state"];me=xy(s["ours"][s["active"]]);best=None
    for step in rows[i+1:i+23]:
        dt=step["frame"]-cur["frame"]
        ns=step["state"]
        if dt>22 or ns["score"]!=s["score"] or ns["mode"]!="normal":break
        b=xy(ns["ball"]);delta=hypot(b[0]-me[0],b[1]-me[1])-dt*.012
        if best is None or delta<best[0]:best=(delta,b)
        if delta<.015 or ns["possession"][0]==0:break
    if best is None:return None
    return direction(best[1],me)
