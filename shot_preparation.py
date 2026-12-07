"""Estimate a coming opponent shot from the currently visible carrier, defenders and goalkeeper."""
from math import atan2, dist, hypot
from tactical_context import xy

M=54.4

def metres(p):
    x,y=xy(p)
    return x*M,y*M

def facts(rows,i):
    s=rows[i]["state"];side,carrier=s["possession"];n=s["active"]
    if side!=1 or carrier<1 or n<1 or s["mode"]!="normal" or s["ball"][0]>-.15:
        return None
    x,y=metres(s["theirs"][carrier]);depth=x+M;width=abs(y)
    if depth<=0 or depth>45 or width>32:return None
    u,v=metres(s["theirs_direction"][carrier]);bx,by=metres(s["ball"]);bu,bv=metres(s["ball_direction"])
    d=hypot(depth,y);gx,gy=-depth/max(.01,d),-y/max(.01,d)
    kp=metres(s["ours"][0]);me=metres(s["ours"][n]);speed=hypot(u,v)
    rivals=[metres(p) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if j and on]
    if len(rivals)<2:return None
    gaps=sorted(dist((x,y),p) for p in rivals)
    screen=20;goal_side=[]
    for px,py in rivals:
        along=(px-x)*gx+(py-y)*gy
        if 0<along<d:
            screen=min(screen,abs((px-x)*gy-(py-y)*gx));goal_side.append(dist((x,y),(px,py)))
    age=0
    for j in range(i-1,max(-1,i-20),-1):
        z=rows[j]["state"]
        if z["possession"]!=[1,carrier] or z["score"]!=s["score"] or z["mode"]!="normal":break
        age+=1
    # Angle subtended by the two posts at the carrier's position.
    opening=abs(atan2(3.66-y,depth)-atan2(-3.66-y,depth))
    toward=u*gx+v*gy;ball_toward=bu*gx+bv*gy
    return [d,depth,width,opening,abs(d-16),abs(d-24),toward,speed,abs(u*gy-v*gx),
        ball_toward,abs(bu*gy-bv*gx),dist((x,y),(bx,by)),s["ball"][2],gaps[0],gaps[1],
        min(goal_side,default=40),screen,sum(g<4 for g in gaps),dist((x,y),kp),
        kp[0]+M,dist((x,y),me),age,float(carrier>6),gaps[0]*opening,screen*opening,
        toward*opening,dist((x,y),kp)*opening]
