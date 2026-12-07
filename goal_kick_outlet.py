"""Find a nearby teammate for a first-time layoff under a descending goal kick."""
from math import dist

from goal_kick_landing import landing,launch
from onside_passing import margin
from passing_targets import held_key,receiver_on_heading,receivers
from tactical_context import KEYS,direction,lane_gap,xy


def opportunity(rows,i,config):
    s=rows[i]["state"]
    n=s["active"]
    if not n or s["possession"][0]!=-1 or not .55<s["ball"][2]<3.35 or s["ball_direction"][2]>-.04:
        return None
    start=launch(rows,i)
    if start is None or i-start<5:
        return None
    # Late in flight the first touch is imminent. Also allow a low bounce, retaining the observed restart.
    point,time=landing(rows,i,start,config)
    if not -1.2<=time<=6.5 or dist(point,xy(s["ours"][n]))*54.4>4.6:
        return None
    ball=xy(s["ball"])
    me=xy(s["ours"][n])
    gap=dist(ball,me)*54.4
    if gap>6:
        return None
    _,_,targets=receivers(s,rows[i-1]["state"])
    rivals=[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    head=held_key(s)
    options=[]
    for key in KEYS:
        shirt,x,y=receiver_on_heading(*point,targets,key,.16)
        end=x,y
        length=dist(point,end)*54.4
        if not shirt or not 4.5<=length<=24 or margin(s,shirt)>-.5 or direction(end,point)!=key:
            continue
        space=min(dist(end,p)*54.4 for p in rivals)
        lane=lane_gap(point,end,rivals)*54.4
        advance=(x-point[0])*54.4
        if space<3.2 or lane<1.35 or advance < -9:
            continue
        score=min(space,10)*.5+min(lane,7)+.12*advance-.08*length+1.4*(key==head)
        options.append((score,shirt,key))
    if not options:
        return None
    _,shirt,key=max(options)
    return dict(launch=start,receiver=shirt,head=key,gap=gap,eta=time)
