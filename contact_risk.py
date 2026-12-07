"""Visible markers of a dangerous first touch near our goal."""
from math import dist
from tactical_context import xy

def conditions(s):
    ball=xy(s["ball"]);n=s["active"];me=xy(s["ours"][n])
    x,y=(a*54.4 for a in ball)
    cover=sum(54.4*p[0]<x-1 and abs((xy(p)[1]-ball[1])*54.4)<11
              for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if on and j not in (0,n))
    box=x < -37.9 and abs(y)<20.2
    last=cover==0
    vx=s["ball_direction"][0]*54.4
    own=s["possession"]==[0,n]
    facing=s["ours_direction"][n][0]*54.4 < -.18
    tight=min(dist(xy(q),me)*54.4 for q,a in zip(s["theirs"],s["theirs_active"]) if a)<1.4
    return {"inside_box":box,"last_defender":last,"box_or_last":box or last,
            "central_danger":x < -31 and abs(y)<14,"running_goalward":facing,
            "goalward_ball":vx<-.25,"against_motion":x < -30 and facing,
            "cover_present":not last,"shoulder_contact":tight,"new_owner":own,
            "loose_inside_box":box and not own}
