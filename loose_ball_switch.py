"""Estimate which defender receives control with and without a switch on an opposition kick."""
from math import dist
import numpy as np
from tactical_context import xy
from opponent_receiver import weights
from running_ball import ball_at
M=54.4
def encode(s,kicker):
    n=s["active"];ball=xy(s["ball"]);bv=xy(s["ball_direction"]);p=xy(s["theirs"][kicker]);pv=xy(s["theirs_direction"][kicker]);me=xy(s["ours"][n])
    sign=1 if ball[1]>=0 else -1
    predicted=[ball_at(s,t) for t in (1,5,12)]
    focus=(.4*(p[0]+predicted[0][0])-.059+.2*me[0],.32*(p[1]+predicted[0][1])+.2*me[1])
    common=[ball[0]*M,abs(ball[1])*M,bv[0]*M,bv[1]*sign*M,s["ball"][2],s["ball_direction"][2],
        (me[0]-ball[0])*M,(me[1]-ball[1])*sign*M,pv[0]*M,pv[1]*sign*M]
    rows=[]
    for j,q in enumerate(s["ours"]):
        x,y=xy(q);v=xy(s["ours_direction"][j]);r=s["ours_roles"][j]
        items=[*common,(x-ball[0])*M,(y-ball[1])*M*sign,(x-me[0])*M,(y-me[1])*sign*M,
               v[0]*M,v[1]*sign*M,dist((x,y),focus)*M,dist((x+4*v[0],y+4*v[1]),focus)*M,
               (dist((x+4*v[0],y+4*v[1]),(-1,0))-dist((p[0]+4*pv[0],p[1]+4*pv[1]),(-1,0)))*M,
               j==n,j==0,r in (1,2,3),r in (4,5,6,7,8)]
        for t,point in zip((1,5,12),predicted):
            items.extend((dist((x,y),point)*M,dist((x+t*v[0],y+t*v[1]),point)*M))
        rows.append(items)
    return np.asarray(rows,dtype=np.float32),np.asarray(s["ours_active"],dtype=bool)
def predict(x,mask,params):
    z=np.clip((x-params["mean"])/params["scale"],-8,8)
    for j in range(2):z=np.maximum(0,z@params[f"w{j}"]+params[f"b{j}"])
    scores=np.where(mask[...,None],z@params["w2"]+params["b2"],-1.e5)
    p=np.exp(scores-scores.max(axis=-2,keepdims=True))
    return p/p.sum(axis=-2,keepdims=True)
def useful(s,kicker,shirt,cfg):
    x,mask=encode(s,kicker);p=predict(x,mask,weights(cfg["path"],cfg["sha256"]))
    return float(p[shirt,0]),float(p[shirt,1])
