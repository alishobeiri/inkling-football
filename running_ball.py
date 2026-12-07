"""Estimate who will reach a low forward ball and give the controlled defender time to respond."""
from math import dist, hypot

import numpy as np

from concession_risk import messages as ranked
from opponent_receiver import weights
from player_context import KEY_TO_ACTION
from tactical_context import direction, xy

GUIDE=("An opponent has played a low ball forward. @ is the defender you control. Read where the "
       "next touch is likely. If you can get there, step across the pass. Otherwise protect the "
       "inside route between the receiver and our goal on the left. Choose one listed button.")
UNCLAIMED=22


def launch(rows,i):
    s=rows[i]["state"]
    if (not i or s["possession"][0]!=-1 or s["mode"]!="normal" or s["ball"][0]>.35
            or s["ball"][2]>1.2 or s["ball_direction"][2]>.3):
        return None
    u,v=xy(s["ball_direction"])
    if u>=-.007 or hypot(u,v)*54.4<.95:
        return None
    for j in range(i-1,max(-1,i-7),-1):
        p=rows[j]["state"]
        if p["mode"]!="normal" or p["score"]!=s["score"]:
            return None
        if p["possession"][0]!=-1:
            return (j+1,p["possession"][1]) if p["possession"][0]==1 else None
    return None


def ball_at(s,t):
    bx,by=xy(s["ball"])
    u,v=xy(s["ball_direction"])
    ticks=(1-.978**t)/.022
    return (bx+ticks*u,by+ticks*v)


def encode(s,age,kicker):
    bx,by=xy(s["ball"])
    u,v=xy(s["ball_direction"])
    speed=hypot(u,v)
    times=(2,5,8,12,18,25)
    projected=[ball_at(s,t) for t in times]
    sign=1 if by>0 else -1
    common=[bx*54.4,abs(by)*54.4,u*54.4,v*sign*54.4,s["ball"][2],s["ball_direction"][2],age]
    feats=[];allowed=[]
    for k in range(UNCLAIMED+1):
        team="ours" if k<11 else "theirs"
        n=k%11
        missing=k==UNCLAIMED
        x,y=(bx,by) if missing else xy(s[team][n])
        dx,dy=(0,0) if missing else xy(s[team+"_direction"][n])
        along=((x-bx)*u+(y-by)*v)*54.4/speed
        across=abs((x-bx)*v-(y-by)*u)*54.4/speed
        distances=[dist((x+dx*t,y+dy*t),q)*54.4 for t,q in zip(times,projected)]
        elastic=[dist((x+dx*min(3,t),y+dy*min(3,t)),q)*54.4-.65*max(0,t-3) for t,q in zip(times,projected)]
        feats.append([*common,(x-bx)*54.4,(y-by)*sign*54.4,dx*54.4,dy*sign*54.4,along,across,
                      *distances,*elastic,team=="ours",n==0,k==s["active"],k==11+kicker,missing])
        allowed.append(missing or s[team+"_active"][n])
    return np.asarray(feats,dtype=np.float32),np.asarray(allowed)


def predictions(x,mask,model):
    z=np.clip((x-model["mean"])/model["scale"],-8,8)
    for i in range(2):
        z=np.maximum(0,z@model[f"w{i}"]+model[f"b{i}"])
    out=z@model["w2"]+model["b2"]
    logits=np.where(mask,out[...,0],-1.e5)
    probs=np.exp(logits-logits.max(axis=-1,keepdims=True))
    return probs/probs.sum(axis=-1,keepdims=True),np.clip(out[...,1]*10,1,30)


def briefing(game,i):
    rows=game["decisions"]
    stamp=launch(rows,i)
    if stamp is None:
        return None
    s=rows[i]["state"];n=s["active"]
    if not n:
        return None
    cfg=game["features"]["running_ball"]
    x,mask=encode(s,i-stamp[0],stamp[1])
    probs,times=predictions(x,mask,weights(cfg["path"],cfg["sha256"]))
    k=int(np.argmax(probs))
    if not 11<k<22 or k==11+stamp[1] or probs[k]<cfg["confidence"]:
        return None
    t=float(times[k])
    if t<2.5:
        return None
    dest=ball_at(s,t)
    if abs(dest[1])>.62 or not -.98<dest[0]<.20:
        return None
    me=xy(s["ours"][n])
    vx,vy=xy(s["ours_direction"][n])
    gap=dist(me,dest)*54.4
    if not 1.5<gap<14 or any(j!=n and on and dist(xy(p),dest)*54.4+2<gap
                               for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"]))):
        return None
    projected=(me[0]+min(2,t)*vx,me[1]+min(2,t)*vy)
    if cfg["approach"]=="meet":
        if dist(projected,dest)*54.4>1.8+.78*max(0,t-2):
            return None
        target=dest
        intent="step into the pass"
    else:
        goal_dist=max(.01,hypot(1+dest[0],dest[1]))
        target=(dest[0]-.06*(1+dest[0])/goal_dist,dest[1]-.06*dest[1]/goal_dist)
        intent="cover the receiver on the goal side"
    turn=direction(target,projected)
    base=ranked(game,i)[-1]["content"].split("preference is ")[1][0]
    if turn=="5" or turn==base:
        return None
    labels={base:KEY_TO_ACTION[base].replace("_"," "),turn:f"turn {KEY_TO_ACTION[turn].replace('_',' ')} to {intent}"}
    time="under half a second" if t<5 else "about a second" if t<12 else "over a second"
    text=f"Their forward pass is rolling into space. Their runner is likely to reach it in {time}. "
    return text+" | ".join(f"{key}={v}" for key,v in labels.items()),tuple(labels)


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["running_ball"]["system"]),dict(role="user",content=cue[0])]
