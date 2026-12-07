"""Observable state and movement features for a contested-touch outcome model."""
from math import dist,hypot

from lead_reception import ahead,dot,unit,vectors
from short_pass_projection import UNIT
from shot_preparation import metres


def inputs(rows,t,f):
    s=rows[t]["state"];n=f["shirt"];opp=f["rival"]
    bv=unit(*f["bv"]);v=f["velocity"];goal=unit(-54.4-f["ball"][0],-f["ball"][1])
    ev=metres(s["theirs_direction"][opp])
    ball_to_body=unit(f["me"][0]-f["ball"][0],f["me"][1]-f["ball"][1])
    body_to_rival=unit(f["enemy"][0]-f["me"][0],f["enemy"][1]-f["me"][1])
    old=s
    for j in range(t-1,max(-1,t-6),-1):
        prior=rows[j]["state"]
        if prior["active"]!=n or prior["mode"]!="normal":break
        old=prior
    prev=metres(old["ours"][n]);body=unit(f["me"][0]-prev[0],f["me"][1]-prev[1])
    helper=min((dist(metres(p),f["ball"]) for shirt,(p,on) in enumerate(zip(s["ours"],s["ours_active"]))
               if shirt not in (0,n) and on),default=30)
    b=[1.,f["side"]==1,f["gap"]/5,f["pressure"]/3.5,f["miss"]/2.,f["time"]/4.,
       min(1,f["speed"]),min(2,f["bspeed"])/2,f["depth"]/55.,f["width"]/35.,
       f["sprint"],min(.9,hypot(*ev)),dot(bv,ball_to_body),dot(body,body_to_rival),
       min(helper,15)/15,max(0,(18-f["depth"])/18),abs(dot(v,goal))]
    x=vectors(f)
    for k,u in UNIT.items():
        x[k]+=[a*y for a in (dot(u,bv),dot(u,body),dot(u,body_to_rival)) for y in b]
    return list(map(float,b)),x
