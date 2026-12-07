"""Offer an onside ground outlet as an outfielder approaches a contested ball."""
from math import dist

from pass_release_routes import route
from passing_targets import held_key
from phase_controls import keys_for
from sampling_protocol import DELIBERATION,MENU_SUFFIX
from short_pass_projection import projected
from shot_preparation import metres

SYSTEM=("You control @ and defend the left goal. When two players are about to reach the ball, "
        "judge whether to play it first time to support or keep moving through the challenge. "
        "A pass button requests a kick. Foot contact and the recipient depend on the next touches. "
        +DELIBERATION+MENU_SUFFIX)
LABELS=keys_for(False,True)
DIRECTIONS=set("12346789")


def approach(rows,i):
    s=rows[i]["state"];n=s["active"]
    if (not n or s["mode"]!="normal" or s["possession"][0]==0 or s["ball"][0]>-.08
            or s["ball"][2]>1.1 or not held_key(s)):
        return
    b=metres(s["ball"]);v=metres(s["ball_direction"])
    gap=dist(b,metres(s["ours"][n]))
    if gap>4.5:
        return
    if s["possession"][0]<0:
        for j in range(i-1,max(-1,i-18),-1):
            z=rows[j]["state"]
            if z["mode"]!="normal" or z["score"]!=s["score"] or z["possession"][0]==0:
                return
            if z["possession"][0]==1:
                break
        else:
            return
    carrier=s["possession"][1]
    vx,vy=metres(s["theirs_direction"][carrier]) if carrier>=0 else v
    def point(t):
        return b[0]+t*vx,b[1]+t*vy
    future,tick=min((dist(projected(s,"ours",n,t),point(t)),t) for t in range(1,5))
    if future>2.1 or (gap>2.1 and future>=gap-.15):
        return
    rival=min(dist(point(tick),projected(s,"theirs",j,tick)) for j,on in enumerate(s["theirs_active"]) if on)
    if rival<=3.6:
        return future,tick,rival


def outlet(s):
    head=held_key(s)
    if not head:
        return
    r=route(s,head,"p")
    if not r or not r["shirt"] or r["offside"] or r["lane"]<1.0 or r["room"]<2.5:
        return
    length=dist(metres(s["ball"]),projected(s,"ours",r["shirt"],4))
    if 4<=length<=29 and r["gain"]>=-14:
        return head,r


def choice(rows,i,key,mode):
    s=rows[i]["state"];n=s["active"]
    if (not n or s["mode"]!="normal" or s["ball"][0]>-.08 or s["ball"][2]>1.4 or
            key not in DIRECTIONS|{"5","r","R","x","s","h","l","p"}):
        return
    # Direct follow-through ends on a change of owner, shirt, score, or open play.
    for j in range(i-1,max(-1,i-9),-1):
        prior=rows[j];z=prior["state"]
        if z["active"]!=n or z["score"]!=s["score"] or z["mode"]!="normal":
            break
        tag=prior.get("target_comparison",{})
        if tag.get("regain_outlet_timing")=="start":
            aim=tag["aim"]
            if (prior["reply"]!="p" or i-j>5 or s["possession"] not in (z["possession"],[-1,-1],[0,n])
                    or key==aim or dist(metres(s["ball"]),metres(s["ours"][n]))>3.5
                    or any(r["reply"] not in (aim,"5") for r in rows[j+1:i])
                    or (key=="5" and held_key(s)==aim)):
                return
            return (f"@ requested the outlet to #{tag['target']} {(i-j)/10:.1f} s ago. "
                    f"{aim}=keep the pass aimed {LABELS[aim].replace('_',' ')} through contact | "
                    f"{key}={LABELS[key].replace('_',' ')}",dict(regain_outlet_timing="follow",original=key,start=j))
        if z["possession"][0]==0 and s["possession"][0]!=0:
            break
    if key=="p":
        return
    if mode=="early":
        f=approach(rows,i)
        if not f:
            return
        phase="Ball still loose" if s["possession"][0]<0 else f"Their #{s['possession'][1]} still has the ball"
        facts=f"{phase}. In {f[1]/10:.1f} s @ projects {f[0]:.1f} m from its path and the nearest opponent {f[2]:.1f} m. "
    else:
        if not i or s["possession"]!=[0,n] or rows[i-1]["state"]["possession"][0]==0:
            return
        for j in range(i-1,max(-1,i-9),-1):
            z=rows[j]["state"]
            if z["mode"]!="normal" or z["active"]!=n or z["score"]!=s["score"] or z["possession"][0]==0:
                return
            if approach(rows,j) and outlet(z):
                break
        else:
            return
        facts=f"@ #{n} has just taken possession after a challenge in our half. "
    candidate=outlet(s)
    if not candidate:
        return
    aim,r=candidate
    desc=(f"Our onside #{r['shirt']} is the likely ground outlet. Projected clearance along the pass "
          f"{r['lane']:.1f} m, room at receiver {r['room']:.1f} m. ")
    labels=(f"p=request the short pass now",f"{key}={LABELS[key].replace('_',' ')}")
    if (s["steps_left"]+n)%2:
        labels=labels[::-1]
    return facts+desc+" | ".join(labels),dict(regain_outlet_timing="start",original=key,aim=aim,target=r["shirt"])
