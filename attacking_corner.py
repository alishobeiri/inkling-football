"""Describe the available support and marking at our attacking corner."""
from math import dist

from tactical_context import direction,lane_gap,xy


def our_corner(s):
    return s["mode"]=="corner" and s["ball"][0]>.9 and s["active"]!=0


def options(s):
    if not our_corner(s):
        return None
    ball=xy(s["ball"])
    rivals=[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    players=[(n,xy(p)) for n,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if on and n not in (0,s["active"])]
    short=[]
    box=[]
    for n,p in players:
        length=dist(ball,p)*54.4
        room=min(dist(p,o)*54.4 for o in rivals)
        head=direction(p,ball)
        if 4<=length<=24 and p[0]>.53 and p[1]*ball[1]>0:
            channel=lane_gap(ball,p,rivals)*54.4
            if room>=2.5 and channel>=1.75:
                short.append((min(room,8)+.6*min(channel,6)-.13*length,n,head))
        if p[0]*54.4>=36 and abs(p[1])*54.4<=19:
            goal=(1.,0.)
            width=abs(p[1])*54.4
            box.append((min(room,6)-.09*dist(p,goal)*54.4-.06*width,n,head,room))
    close=max(short,default=None)
    central=max(box,default=None)
    ours=sum(1 for _,p in players if p[0]>.68 and abs(p[1])*54.4<18)
    theirs=sum(1 for p in rivals if p[0]>.68 and abs(p[1])*54.4<18)
    cover=sum(1 for _,p in players if p[0]<.30)
    return dict(short=close[1] if close else None,short_aim=close[2] if close else None,
                target=central[1] if central else None,aim=central[2] if central else None,
                separation=central[3] if central else None,our_box=ours,their_box=theirs,cover=cover)
