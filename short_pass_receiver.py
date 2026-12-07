"""Estimate the next teammate to receive an attempted short pass using the last visible movement."""
from math import dist, hypot

import numpy as np

from passing_targets import held_key, receivers, receiver_on_heading
from tactical_context import lane_gap, xy
from turnover_steps import VECTORS

NO_COMPLETION = 11


def encode(rows, i, power_distance=.16):
    s = rows[i]["state"]
    passer = s["active"]
    mx, my, options = receivers(s,rows[i-1]["state"] if i else None)
    head = held_key(s)
    if head is None:
        raise ValueError("A short-pass forecast needs a visible held direction")
    hx, hy = VECTORS[head]
    nominal = receiver_on_heading(mx,my,options,head,power_distance)[0]
    side = 1 if my >= 0 else -1
    nearby = [xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    previous_heading = head
    age = 0
    recent_kick = 9
    last_owner = 0
    for t in range(i-1,max(-1,i-9),-1):
        earlier = rows[t]
        z = earlier["state"]
        if z["score"]!=s["score"] or z["mode"]!="normal" or z["possession"]!=s["possession"]:
            break
        last_owner += 1
        if age == i-t-1:
            previous_heading = held_key(z)
            if previous_heading == head:
                age += 1
        if recent_kick==9 and earlier.get("reply") in ("s","h","l","p"):
            recent_kick=i-t
    px,py=VECTORS.get(previous_heading,(0.,0.))
    u,v=xy(s["ours_direction"][passer])
    bx,by=xy(s["ball"])
    bu,bv=xy(s["ball_direction"])
    pressure=sorted(dist((mx,my),p)*54.4 for p in nearby)
    common = [mx*54.4, abs(my)*54.4, (bx-mx)*54.4, (by-my)*54.4*side, s["ball"][2],
              hx,hy*side,px,py*side,u*54.4,v*54.4*side,bu*54.4,bv*54.4*side,
              age,recent_kick,last_owner,*pressure[:2],float("sprint" in s["sticky"])]
    predicted={n:(x,y) for n,x,y in options}
    data=[]
    mask=[]
    for n in range(NO_COMPLETION+1):
        rx,ry=predicted.get(n,(mx,my))
        dx,dy=rx-mx,ry-my
        length=max(.001,hypot(dx,dy))
        vx,vy=xy(s["ours_direction"][n]) if n<NO_COMPLETION else (0.,0.)
        toward=(hx*dx+hy*dy)/length
        across=abs(dx*hy-dy*hx)/length
        momentum=(u*dx+v*dy)/(max(.001,hypot(u,v))*length)
        earlier=(px*dx+py*dy)/length
        room=min(dist((rx,ry),p) for p in nearby)*54.4
        lane=54.4*min(.4,lane_gap((mx,my),(rx,ry),nearby))
        data.append([*common,dx*54.4,dy*54.4*side,length*54.4,toward,across,momentum,earlier,
                     vx*54.4,vy*54.4*side,room,lane,n==nominal,n==0,n==NO_COMPLETION])
        mask.append(n in predicted or n==NO_COMPLETION)
    return np.asarray(data,dtype=np.float32),np.asarray(mask),nominal
