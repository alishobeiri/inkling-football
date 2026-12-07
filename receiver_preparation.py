"""Use recent visible movement to distinguish a possible pass from an imminent one."""
from math import dist, hypot

import numpy as np

from lead_reception import dot, unit
from shot_preparation import metres

NONE=11


def inputs(rows,t,options):
    s=rows[t]['state']
    owner=s['possession'][1]
    age=0
    for i in range(t-1,max(-1,t-21),-1):
        prior=rows[i]['state']
        if prior['mode']!='normal' or prior['score']!=s['score'] or prior['possession']!=[1,owner]:
            break
        age+=1
    older=rows[t-min(age,3)]['state']
    body=metres(s['theirs'][owner]);velocity=metres(s['theirs_direction'][owner])
    ball=metres(s['ball']);roll=metres(s['ball_direction'])
    old_body=metres(older['theirs'][owner]);old_v=metres(older['theirs_direction'][owner])
    old_ball=metres(older['ball']);old_roll=metres(older['ball_direction'])
    offset=(ball[0]-body[0],ball[1]-body[1])
    goal_axis=unit(-54.4-body[0],-body[1])
    nearest=min(dist(body,metres(p)) for p,on in zip(s['ours'],s['ours_active']) if on)
    old_gap=min(dist(old_body,metres(p)) for p,on in zip(older['ours'],older['ours_active']) if on)
    common=[age,54.4+body[0],abs(body[1]),hypot(*velocity),hypot(*roll),dist(velocity,old_v),
            dist(roll,old_roll),hypot(*offset),dist(old_ball,old_body),dot(velocity,goal_axis),
            dot(offset,goal_axis),dot(roll,goal_axis),nearest,old_gap-nearest,s['ball'][2]]
    width=len(options[0]['x'])
    def option(c):
        j=c['shirt']
        p=metres(s['theirs'][j]);v=metres(s['theirs_direction'][j])
        rv=metres(older['theirs_direction'][j])
        axis=unit(p[0]-body[0],p[1]-body[1])
        return [*c['x'],dot(axis,velocity),dot(axis,old_v),dot(axis,offset),dot(axis,roll),dot(axis,old_roll),
                dot(axis,v),dist(v,rv),float(s['theirs_roles'][j]==9),0.,*common]
    encoded=[(c['shirt'],option(c)) for c in options]
    encoded.append((NONE,[0.]*(width+8)+[1.,*common]))
    x=np.zeros((12,len(encoded[-1][1])),np.float32)
    mask=np.zeros(12,bool)
    for j,v in encoded:
        x[j]=v
        mask[j]=True
    return x,mask


def forecasts(x,mask,model):
    z=np.clip((x-model['mean'])/model['scale'],-6,6)
    for i in range(2):
        z=np.maximum(0,z@model[f'w{i}']+model[f'b{i}'])
    out=z@model['w2']+model['b2']
    logits=np.where(mask,out[...,0],-1e8)
    p=np.exp(logits-logits.max(axis=-1,keepdims=True))
    arrival=p/p.sum(axis=-1,keepdims=True)
    danger=1/(1+np.exp(-np.clip(out[...,1],-30,30)))
    joint=arrival*danger
    joint[...,NONE]=0
    return arrival,joint


def warning(rows,t,prior,model,threshold):
    from exposed_pass_receiver import candidates
    s=rows[t]['state']
    options=candidates(s,prior)
    if not options:
        return
    x,mask=inputs(rows,t,options)
    _,p=forecasts(x,mask,model)
    j=int(p.argmax())
    if p[j]>=threshold:
        return dict(shirt=j,probability=round(float(p[j]),4),passer=s['possession'][1],actor=s['active'])
