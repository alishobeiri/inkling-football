"""Find an imminent, contested touch in our half using only the current ball and player movement."""
from math import dist
from protected_pass import turn
from tactical_context import xy

M=54.4


def approach(rows,i):
    if not i:
        return None
    s=rows[i]["state"]
    n=s["active"]
    if (not n or s["mode"]!="normal" or s["possession"][0]==0 or not -.99<s["ball"][0]<0
        or s["ball"][2]>1.35 or "dribble" in s["sticky"]):
        return None
    if s["possession"][0]!=1:
        for t in range(i-1,max(-1,i-31),-1):
            z=rows[t]["state"]
            if z["mode"]!="normal" or z["score"]!=s["score"] or z["possession"][0]==0:
                return None
            if z["possession"][0]==1:
                break
        else:
            return None
    me=xy(s["ours"][n])
    vel=xy(s["ours_direction"][n])
    ball=xy(s["ball"])
    movement=xy(s["ball_direction"])
    next_ball=ball[0]+movement[0],ball[1]+movement[1]
    next_me=me[0]+vel[0],me[1]+vel[1]
    if dist(me,ball)*M>3 or dist(next_me,next_ball)*M>1.9:
        return None
    near=min(dist(next_ball,xy(q))*M for q,on in zip(s["theirs"],s["theirs_active"]) if on)
    if near>3:
        return None
    return dict(shirt=n,exit=turn(s),their_gap=round(near,2),ball_gap=round(dist(me,ball)*M,2),
                side=s["possession"][0],x=round(ball[0]*M,1))
