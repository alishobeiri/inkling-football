"""Estimate who will be on a short passing angle when the kick reaches the ball."""
from math import acos, cos, dist, hypot, pi, sin

from shot_preparation import metres
from tactical_context import KEYS

UNIT={k:(cos(i*pi/4),sin(i*pi/4)) for i,k in enumerate(KEYS)}


def projected(state,side,shirt,ticks):
    x,y=metres(state[side][shirt])
    dx,dy=metres(state[side+"_direction"][shirt])
    return x+ticks*dx,y+ticks*dy


def ranked_receivers(state,heading,ticks,power):
    """Inputs are the visible positions and movement in one observation, in pitch metres."""
    n=state["active"]
    origin=projected(state,"ours",n,ticks)
    ux,uy=UNIT[heading]
    manual=(origin[0]+power*ux,origin[1]+power*uy)
    options=[]
    for j,on in enumerate(state["ours_active"]):
        if not on or n==j:
            continue
        pos=projected(state,"ours",j,ticks)
        run=7*min(1,.3+dist(origin,pos)*.05)**.7
        point=projected(state,"ours",j,ticks+run)
        x,y=point[0]-origin[0],point[1]-origin[1]
        angle=acos(max(-1,min(1,(x*ux+y*uy)/max(.001,hypot(x,y)))))/pi
        score=angle+.8*min(1,dist(point,manual)/70)**.8
        options.append((score,j,point))
    return sorted(options)
