"""Rank controls from the positions and velocities of all 22 players, the ball and recent inputs."""
import numpy as np
from action_availability import ranked_scores
from demonstration_context import measurements
from demonstration_scout import scores, weights
from mirrored_scout import REFLECT, REMAP, reflection
from player_context import ACTION_KEYS, KEY_TO_ACTION
from tactical_context import xy

ROLE_MIRROR={2:3,3:2,6:7,7:6}


def inputs(s,history,prior):
    n=s["active"];bx,by=xy(s["ball"]);mx,my=xy(s["ours"][n])
    flip=by<0 or by==0 and my<0
    sign=-1 if flip else 1
    f=measurements(s,history[-4:]);usual=scores(f,prior)
    field=np.fromiter(f.values(),dtype=np.float32)
    if flip:
        take,signs=reflection(tuple(f))
        field=field[take]*signs;usual=usual[REMAP]
    recent=np.zeros((2,19),dtype=np.float32)
    for j,row in enumerate(reversed(history[-2:])):
        if row["state"]["score"]!=s["score"]:
            break
        k=row["reply"];k=REFLECT.get(k,k) if flip else k
        if k in ACTION_KEYS:
            recent[j,ACTION_KEYS.index(k)]=1
    clock=(3001-s["steps_left"])/3001
    score=np.clip(s["score"][0]-s["score"][1],-3,3)/3
    field=np.r_[field,usual,recent.ravel(),clock,score,s["ball_direction"][2]].astype(np.float32)
    players=np.zeros((2,11,23),dtype=np.float32);available=np.zeros((2,11),dtype=bool)
    for side,team in enumerate(("ours","theirs")):
        for i,(p,on) in enumerate(zip(s[team],s[team+"_active"])):
            if not on:
                continue
            x,y=xy(p);vx,vy=xy(s[team+"_direction"][i])
            role=s[team+"_roles"][i];role=ROLE_MIRROR.get(role,role) if flip else role
            players[side,i,:13]=[x,y*sign,x-bx,(y-by)*sign,x-mx,(y-my)*sign,50*vx,50*vy*sign,
                np.hypot(x-bx,y-by),np.hypot(x-mx,y-my),side,side==0 and i==n,s["possession"]==[side,i]]
            players[side,i,13+role]=1
            available[side,i]=True
    return players,available,field,usual,flip


def rank(players,available,field,usual,model):
    h=np.maximum(0,players@model["w_player0"]+model["b_player0"])
    h=np.maximum(0,h@model["w_player1"]+model["b_player1"])
    q=h@model["w_attention"]+model["b_attention"]
    q=np.where(available[...,None],q,-1e5)
    attention=np.exp(q-q.max(axis=-2,keepdims=True))
    attention/=attention.sum(axis=-2,keepdims=True)
    pooled=np.swapaxes(attention,-1,-2)@h
    maximum=np.where(available[...,None],h,-1e5).max(axis=-2)
    z=np.concatenate((np.clip((field-model["mean"])/model["scale"],-8,8),
                      pooled.reshape(*field.shape[:-1],-1),maximum.reshape(*field.shape[:-1],-1)),axis=-1)
    for i in range(2):
        z=np.maximum(0,z@model[f"w_out{i}"]+model[f"b_out{i}"])
    return usual+z@model["w_out2"]+model["b_out2"]


def messages(game,index):
    rows=game["decisions"];s=rows[index]["state"];cfg=game["features"]["spatial_scout"]
    if cfg["scope"]=="defense" and (s["possession"][0]==0 or s["ball"][0]>.10):
        return None
    info=game["features"]["demonstration_scout"]
    p,m,x,u,flip=inputs(s,rows[max(0,index-4):index],weights(info["path"],info["sha256"]))
    v=u+cfg["weight"]*(rank(p,m,x,u,weights(cfg["path"],cfg["sha256"]))-u)
    if flip:v=v[REMAP]
    v=ranked_scores(s,v,game["features"].get("action_availability"))
    a,b=np.argsort(-v)[:2];first,second=ACTION_KEYS[a],ACTION_KEYS[b]
    phase=("restart" if s["mode"]!="normal" else "our carrier" if s["possession"]==[0,s["active"]] else
           "their carrier" if s["possession"][0]==1 else "loose ball" if s["possession"][0]==-1 else "support")
    strength="clear" if v[a]-v[b]>1 else "slight"
    text=(f"Phase {phase}. From past demonstrations, the {strength} preference is "
          f"{first}={KEY_TO_ACTION[first].replace('_',' ')}. Alternative {second}={KEY_TO_ACTION[second].replace('_',' ')}.")
    return [dict(role="system",content=game["system_prompt"]),dict(role="user",content=text)]
