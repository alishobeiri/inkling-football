"""Estimate whether an own-half pass can reach a teammate who can keep possession."""
from math import dist, exp, hypot

from offside_attempt import initial_request
from onside_passing import POWER, margin
from passing_targets import held_key, receivers, receiver_on_heading
from short_pass_projection import UNIT, projected
from shot_preparation import metres


def geometry(rows, i, button, aim=None):
    s = rows[i]["state"]
    n = s["active"]
    head = aim or held_key(s)
    if button not in POWER or not head or not n or s["ball"][0] >= 0 or not initial_request(rows,i):
        return
    pitch = receivers(s,rows[i-1]["state"] if i else None)
    shirt = receiver_on_heading(*pitch,head,POWER[button])[0]
    origin = metres(s["ours"][n])
    target = metres(s["ours"][shirt])
    length = max(.1,dist(origin,target))
    u,v = metres(s["ours_direction"][n])
    dx,dy = (target[0]-origin[0])/length,(target[1]-origin[1])/length
    rivals = [j for j,on in enumerate(s["theirs_active"]) if on]
    def clearance(point, t):
        return min(dist(point,projected(s,"theirs",j,t)) for j in rivals)
    pressure = clearance(origin,0)
    space = clearance(target,0)
    future = projected(s,"ours",shirt,6)
    remaining = clearance(future,6)
    lane = min(clearance((origin[0]+f*(future[0]-origin[0]),origin[1]+f*(future[1]-origin[1])),6*f)
               for f in (.25,.5,.75))
    hu,hv = UNIT[head]
    near = min((dist(target,metres(s["theirs"][j])),j) for j in rivals)[1]
    recent = 0
    for j in range(i-1,max(-1,i-12),-1):
        z=rows[j]["state"]
        if z["active"]!=n or z["possession"]!=[0,n] or z["mode"]!="normal" or z["score"]!=s["score"]:break
        recent+=1
    common=[origin[0],abs(origin[1]),pressure,space,remaining,remaining-space,lane,
            length,dx,abs(dy),u*dx+v*dy,hypot(u,v),hu*dx+hv*dy,hu*u+hv*v,
            target[0],abs(target[1]),margin(s,shirt),recent,float(shirt==0),
            float("sprint" in s["sticky"]),dist(metres(s["ball"]),origin)]
    return dict(shirt=shirt,rival=near,space=space,room=remaining,lane=lane,pressure=pressure,
                vector=common+[float(button==k) for k in ("p","h")]
                +[v*float(button==k) for k in ("p","h") for v in (length,dx,space,remaining,pressure,lane)])


def risk(f,model):
    w=model["weights"]
    score=w[0]+sum(b*max(-6,min(6,(v-m)/s)) for v,m,s,b in zip(f["vector"],model["mean"],model["scale"],w[1:]))
    return 1/(1+exp(-max(-30,min(30,score))))
