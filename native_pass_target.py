"""Predict the engine-selected receiver from the field visible at the pass request."""
from math import acos, hypot, pi

import numpy as np

from moving_offside import projection
from onside_passing import POWER
from passing_targets import held_key, receiver_on_heading, receivers
from tactical_context import xy
from turnover_steps import VECTORS


def geometry(rows,i,k):
    s=rows[i]["state"];n=s["active"];head=held_key(s)
    pitch=receivers(s,rows[i-1]["state"] if i else None);mx,my,targets=pitch
    nominal=receiver_on_heading(*pitch,head,POWER[k])[0]
    hx,hy=VECTORS[head];u,v=xy(s["ours_direction"][n]);speed=hypot(u,v)
    bx,by=(u/speed,v/speed) if speed>.0005 else (hx,hy)
    old=held_key(rows[max(0,i-1)]["state"]);px,py=VECTORS.get(old,(hx,hy))
    vals={};margins=np.full(11,-100.)
    for shirt,rx,ry in targets:
        dx,dy=rx-mx,ry-my;length=max(.001,hypot(dx,dy))
        def angle(x,y):return acos(max(-1,min(1,(x*dx+y*dy)/length)))/pi
        a=angle(hx,hy);body=angle(bx,by);previous=angle(px,py)
        separation=min(1,hypot(dx-hx*POWER[k],dy-hy*POWER[k])*54.4/70)**.8
        orig=xy(s["ours"][shirt]);distance=length*54.4/45
        vals[shirt]=[a,body,previous,separation,distance,dx,dy*hy,float(nominal==shirt),
                     a*min(1,3*speed*54.4),body*min(1,3*speed*54.4),abs(a-body),abs(a-previous),
                     abs(distance-POWER[k]*54.4/45),hypot(rx-orig[0],ry-orig[1])*10]
        margins[shirt]=projection(s,shirt,5)
    dim=len(next(iter(vals.values())));x=np.zeros((11,dim*2+3));mask=np.zeros(11,dtype=bool)
    for shirt,features in vals.items():
        x[shirt]=features+[v*float(k=="p") for v in features]+[features[0]*int(k=="h"),features[1]*int(k=="h"),features[3]*int(k=="h")]
        mask[shirt]=True
    return x,mask,nominal,margins


def dist(x,m,w):
    logits=np.where(m,x@w,-1e5)
    e=np.exp(logits-logits.max(axis=1,keepdims=True))
    return e/e.sum(axis=1,keepdims=True)
