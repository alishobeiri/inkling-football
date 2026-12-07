"""Recognize a new, contested recovery and describe the defender's actual movement on that touch."""
from math import dist, hypot
from passing_targets import held_key
from protected_pass import turn
from tactical_context import direction, xy

METRES = 54.4

def recovery(rows,i):
    if not i:
        return None
    s=rows[i]["state"]
    n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n] or s["ball"][0]>=0 or s["ball"][2]>1.5:
        return None
    for j in range(i-1,max(-1,i-41),-1):
        old=rows[j]["state"]
        if old["mode"]!="normal" or old["score"]!=s["score"] or old["possession"][0]==0:
            return None
        if old["possession"][0]==1:
            break
    else:
        return None
    ball=xy(s["ball"]);me=xy(s["ours"][n])
    rival=min((k for k,on in enumerate(s["theirs_active"]) if on),key=lambda k:dist(ball,xy(s["theirs"][k])))
    opp=xy(s["theirs"][rival])
    gap=dist(ball,opp)*METRES
    if gap>3 or dist(me,ball)*METRES>2:
        return None
    velocity=xy(s["ours_direction"][n]); speed=hypot(*velocity)*METRES
    momentum=direction(velocity,(0,0))
    return dict(gap=gap,speed=speed,depth=(ball[0]+1)*METRES,width=abs(ball[1])*METRES,
                goalward=velocity[0]*METRES<-.15,back_to_play=opp[0]<me[0],facing=held_key(s),
                momentum=momentum,space=turn(s),rival=rival,loose_ticks=i-j-1)
