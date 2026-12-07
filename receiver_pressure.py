"""Describe the next move available to the likely receiver of a proposed pass."""
from math import dist,hypot
import numpy as np

from pass_counter_risk import pass_facts
from tactical_context import lane_gap,xy


def features(rows,i,key,aim=None):
    base,info=pass_facts(rows,i,key,aim)
    s=rows[i]["state"]
    receiver=info["receiver"]
    end=info["end"]
    me=xy(s["ours"][s["active"]])
    rx,ry=xy(s["ours"][receiver])
    vx,vy=xy(s["ours_direction"][receiver])
    opponents=[(xy(p),xy(v)) for p,v,on in zip(s["theirs"],s["theirs_direction"],s["theirs_active"]) if on]
    ranked=sorted((dist(end,pos),pos,vel) for pos,vel in opponents)
    rooms=[]
    for t in (0,3,7):
        landing=(rx+t*vx,ry+t*vy)
        marking=sorted(dist(landing,(x+t*u,y+t*v))*54.4 for (x,y),(u,v) in opponents)
        rooms+=marking[:2]+[sum(gap<5.5 for gap in marking)]
    friends=[xy(p) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if j!=receiver and on]
    future=[(x+4*u,y+4*v) for (x,y),(u,v) in opponents]
    options=[]
    for p in friends:
        gap=dist(end,p)*54.4
        if 3<=gap<=24:
            lane=min(10,lane_gap(end,p,future)*54.4)
            safe=min(dist(p,opp)*54.4 for opp in future)
            options.append((min(lane,safe),p[0]>=rx))
    nearest,op,vel=ranked[0]
    dx,dy=end[0]-me[0],end[1]-me[1]
    length=max(.01,hypot(dx,dy))
    spread=sum(value>=2.5 for value,_ in options)
    forward=sum(value>=2.5 and ahead for value,ahead in options)
    shooting_lane=min(20,lane_gap(end,(1.,0.),future)*54.4)
    blockers=sum(j and p[0]>rx and abs(p[1])<.35 for j,(p,_) in enumerate(opponents))
    other=[*rooms, min(dist(end,p) for p in friends)*54.4,spread,forward,
           max((v for v,_ in options),default=0),shooting_lane,blockers,
           ((op[0]-end[0])*dx+(op[1]-end[1])*dy)*54.4/length,
           (vx*dx+vy*dy)*54.4/length,(vel[0]*dx+vel[1]*dy)*54.4/length,
           int((op[0]-end[0])*dx+(op[1]-end[1])*dy>0),nearest*54.4]
    return np.r_[base,np.asarray(other,np.float32)],dict(info,exits=spread,forward_exits=forward,closing=rooms[0]-rooms[6])


def predict(x,params):
    z=((np.asarray(x)-params["mean"])/params["scale"]).clip(-6,6)
    for j in (0,1):
        z=np.maximum(0,z@params[f"w{j}"]+params[f"b{j}"])
    return 1/(1+np.exp(-(z@params["w2"]+params["b2"]).clip(-28,28)))


GUIDE=("You control @. A teammate can receive a pass and still lose it on the first touch. Compare who is "
       "closing on each receiver and whether the receiver has a clear next pass. Preserve a through ball "
       "or cross that creates a shooting chance. Choose one displayed button.")


def briefing(game,i):
    import re
    from opponent_receiver import weights
    from pass_counter_risk import POWER,predictions,ready
    from player_context import KEY_TO_ACTION,messages_at
    rows=game["decisions"]
    if not ready(rows,i):
        return None
    fs=game["features"].copy()
    cfg=fs.pop("receiver_pressure")
    ordinary=messages_at(dict(game,features=fs),i)[1]["content"]
    keys=re.findall(r"(?:^|\s)([^\s=]+)=",ordinary)
    if len(keys)!=2 or len(set(keys))!=2 or any(k not in POWER for k in keys):
        return None
    cfg2=cfg["counter"]
    trap_model=weights(cfg["path"],cfg["sha256"])
    counter_model=weights(cfg2["path"],cfg2["sha256"])
    choices={}
    for k in keys:
        x,info=features(rows,i,k)
        receipt,trapped=map(float,predict(x,trap_model))
        _,danger,attack=predictions(x[:len(counter_model["mean"])],counter_model)
        choices[k]=dict(info,trapped=trapped,secure=receipt*(1-trapped),danger=float(danger),attack=float(attack))
    best,worst=sorted(keys,key=lambda k:choices[k]["trapped"])
    a,b=choices[best],choices[worst]
    if (b["trapped"]<cfg["threshold"] or b["trapped"]<a["trapped"]+.04 or
            a["secure"]<b["secure"]+.03 or not a["onside"] or a["attack"]<b["attack"]-.035 or a["danger"]>b["danger"]+.025):
        return None
    if a["receiver"]==b["receiver"] and cfg["mode"]=="different_runner":
        return None
    def describe(k):
        f=choices[k]
        reply=("marker closing on receiver" if f["closing"]>1 else "receiver closely marked" if f["room"]<3.5 else "receiver has space")
        exits="no clear next pass" if not f["exits"] else "one clear next pass" if f["exits"]==1 else "several clear next passes"
        incoming="higher first-touch risk" if k==worst else "more likely to keep the first touch"
        return f"{k}={KEY_TO_ACTION[k].replace('_',' ')}, {reply}, {exits}, {incoming}"
    preamble=("Both passes aim at the same teammate. The delivery changes their first touch." if a["receiver"]==b["receiver"] else
              "These passes are likely to reach different teammates. Compare their first touch and support.")
    return preamble+" "+" | ".join(describe(k) for k in keys),tuple(keys),dict(button=best,same=a["receiver"]==b["receiver"])


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["receiver_pressure"]["system"]),dict(role="user",content=cue[0])]
