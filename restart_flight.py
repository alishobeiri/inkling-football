"""Track an opponent's long free kick from the moment it is in flight."""
from functools import lru_cache
from hashlib import sha256
import json
from math import hypot, sqrt
from pathlib import Path

from passing_targets import held_key
from player_context import ACTION_KEYS,KEY_TO_ACTION
from tactical_context import direction,xy

GUIDE=("You defend the left goal. @ is the outfielder you control. Their free kick is in flight. "
       "Read its expected drop and the nearby runner before moving. If your keeper or a teammate "
       "has the easier claim, stay goal-side. When you can reach it first, get in position for the clearance. "
       "Choose one displayed button.")

def opposing(s):
    if s["mode"]!="free_kick" or s["ball"][0]<-.35:
        return False
    bx,by=xy(s["ball"])
    def gap(team):
        return min(hypot(x-bx,y-by) for p,on in zip(s[team],s[team+"_active"]) if on for x,y in [xy(p)])
    return gap("theirs")+.025<gap("ours")


def launch(rows,i):
    s=rows[i]["state"]
    if s["mode"]!="normal" or s["possession"][0]!=-1 or s["ball"][2]<1.65 or s["ball_direction"][0]*54.4>-.55:
        return None
    for j in range(i-1,max(-1,i-38),-1):
        before=rows[j]["state"]
        if before["score"]!=s["score"]:return None
        if before["mode"]!="normal":
            return j if opposing(before) else None
        if before["possession"][0]!=-1:return None
    return None


def flight_features(rows,i,start):
    s=rows[i]["state"]
    x,y=xy(s["ball"]);vx,vy=xy(s["ball_direction"])
    x,y,vx,vy=(v*54.4 for v in (x,y,vx,vy))
    z=s["ball"][2];vz=s["ball_direction"][2]
    dt=(vz+sqrt(max(0,vz*vz+.16*(z-1.65))))/.08
    dt=max(.01,min(40,dt));speed=hypot(vx,vy)
    # Quadratic air resistance gradually shortens horizontal travel.
    from math import log1p
    tdrag=log1p(.015*speed*dt)/max(.00001,.015*speed)
    if i-start>2:
        u,v=xy(rows[i-2]["state"]["ball_direction"])
        ax,ay=(vx-u*54.4)/2,(vy-v*54.4)/2
    else:ax,ay=0.,0.
    return (x,y),dt,[1.,vx*tdrag,vy*tdrag,vx*dt,vy*dt,ax*dt*dt,ay*dt*dt,dt,vz,z,speed*dt]


@lru_cache(maxsize=4)
def parameters(path,sig):
    raw=(Path(__file__).resolve().parent/path).read_bytes()
    if sha256(raw).hexdigest()!=sig:raise ValueError("The frozen free-kick flight forecast changed")
    return json.loads(raw)["weights"]


def briefing(game,i):
    rows=game["decisions"];s=rows[i]["state"];n=s["active"]
    if n==0:return None
    start=launch(rows,i)
    if start is None:return None
    (bx,by),dt,vec=flight_features(rows,i,start)
    cfg=game["features"]["restart_flight"];w=parameters(cfg["path"],cfg["sha256"])
    px=bx+sum(a*b for a,b in zip(vec,w[0]));py=by+sum(a*b for a,b in zip(vec,w[1]))
    if not -53<=px<=-16 or abs(py)>23:return None
    me=xy(s["ours"][n]);ux,uy=xy(s["ours_direction"][n]);mx,my=(v*54.4 for v in me)
    g=hypot(px-mx,py-my)
    if g>max(8,min(21,dt*.9+4)):return None
    def distance(team,k,p):
        x,y=xy(p);vx,vy=xy(s[team+"_direction"][k])
        return hypot((x+min(dt,5)*vx)*54.4-px,(y+min(dt,5)*vy)*54.4-py)
    opponent=min(distance("theirs",k,p) for k,p in enumerate(s["theirs"]) if s["theirs_active"][k])
    help_gap=min(distance("ours",k,p) for k,p in enumerate(s["ours"]) if k!=n and s["ours_active"][k])
    if opponent>max(7,dt*.9+2):return None
    heading=held_key(s);sprint="sprint" in s["sticky"]
    target=(px-1.7,py*.97) if cfg["approach"]=="screen" else (px,py)
    turn=direction((target[0]/54.4,target[1]/54.4),(me[0]+ux*2,me[1]+uy*2))
    if hypot(mx-target[0],my-target[1])<1.2:
        turn="x" if heading else "5"
    elif turn==heading:
        turn="r" if not sprint and g>4 else "5"
    from concession_risk import messages as original
    usual=original(game,i)[-1]["content"].split("preference is ")[1][0]
    name=lambda k:KEY_TO_ACTION[k].replace("_"," ")
    if usual==turn or (turn=="5" and (usual==heading or usual=="r" and sprint)):return None
    if dt<=2 and cfg["approach"]=="meet" and g<2.8:
        if usual in ("s","h"):return None
        turn="h"
    labels={usual:name(usual),turn:"clear the dropping ball" if turn=="h" else
            "stay in position" if turn=="x" else "continue the current run" if turn=="5" else
            ("sprint" if turn=="r" else "move "+name(turn))+(" to cover the striker" if cfg["approach"]=="screen" else " to meet the drop")}
    eta="over a second" if dt>10 else "half to one second" if dt>5 else "under half a second"
    theirs="A striker can contest it." if opponent<g+2 else "Our route is shorter than the striker's."
    support=" Another teammate covers the drop." if help_gap<g-2 else ""
    text=f"Their long free kick drops in {eta}. @ is "+("within 4 m" if g<4 else "4–10 m" if g<10 else "over 10 m")+f" away. {theirs}{support}"
    return text+" "+" | ".join(f"{k}={labels[k]}" for k in sorted(labels,key=ACTION_KEYS.index)),tuple(labels)


def messages(game,index):
    cue=briefing(game,index)
    if cue:return [dict(role="system",content=game["features"]["restart_flight"]["system"]),dict(role="user",content=cue[0])]
