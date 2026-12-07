"""Estimate where an opponent's goal kick will be contested from its observed flight."""
from functools import lru_cache
from hashlib import sha256
import json
from math import dist,hypot,log1p,sqrt
from pathlib import Path

from passing_targets import held_key
from tactical_context import direction,xy

GUIDE=("You control @. Their goalkeeper has kicked long. The landing estimate uses the observed flight. "
       "A teammate closer to the drop can challenge while you cover the ball that comes off the challenge. "
       "If you are closest, judge whether you can get there before their receiver. Choose one displayed button.")


def opposing(s):
    return s["mode"]=="goal_kick" and s["ball"][0]>.65


def launch(rows,i):
    s=rows[i]["state"]
    if s["mode"]!="normal" or s["possession"][0]!=-1 or s["ball"][2]<1 or s["ball_direction"][0]>=0:
        return None
    for j in range(i-1,max(-1,i-45),-1):
        z=rows[j]["state"]
        if z["score"]!=s["score"]:
            break
        if z["mode"]!="normal":
            return j+1 if opposing(z) else None
        if z["possession"][0]!=-1:
            break
        following=rows[j+1]["state"]
        if deflected(z,following):
            break
    return None


def flight(s,age):
    x,y=xy(s["ball"])
    vx,vy=xy(s["ball_direction"])
    x,y,vx,vy=(a*54.4 for a in (x,y,vx,vy))
    z=s["ball"][2]
    vz=s["ball_direction"][2]
    t=max(.1,min(45.,(vz+sqrt(max(0.,vz*vz+.16*(z-1.55))))/.08))
    speed=hypot(vx,vy)
    drag=log1p(.015*speed*t)/max(.0001,.015*speed)
    return [1.,age,z,vz,vx,vy,t,drag,vx*t,vy*t,vx*drag,vy*drag,x,abs(y),speed*t]


def deflected(s,z):
    if s["ball"][2]>=3:
        return False
    u,v=xy(s["ball_direction"])
    a,b=xy(z["ball_direction"])
    if hypot(a-u,b-v)*54.4<=.75 and z["ball_direction"][2]-s["ball_direction"][2]<=.45:
        return False
    ball=xy(s["ball"])
    return any(dist(xy(p),ball)*54.4<3.4 for team in ("ours","theirs")
               for p,on in zip(s[team],s[team+"_active"]) if on)


@lru_cache(maxsize=2)
def parameters(path,signature):
    raw=(Path(__file__).resolve().parent/path).read_bytes()
    if sha256(raw).hexdigest()!=signature:
        raise ValueError("The goal-kick landing model changed")
    return json.loads(raw)


def landing(rows,i,start,config):
    s=rows[i]["state"]
    sign=1 if rows[start]["state"]["ball_direction"][1]>=0 else -1
    f=flight(s,i-start)
    for k in (5,9,11):
        f[k]*=sign
    p=parameters(config["path"],config["sha256"])
    v=[(x-m)/d for x,m,d in zip(f,p["mean"],p["scale"],strict=True)]
    dx,dy,time=(sum(a*b for a,b in zip(v,col,strict=True)) for col in zip(*p["weights"]))
    bx,by=xy(s["ball"])
    return (bx+dx/54.4,by+sign*dy/54.4),time


def briefing(game,i):
    from player_context import KEY_TO_ACTION,messages_at
    rows=game["decisions"]
    start=launch(rows,i)
    if start is None or i-start<4:
        return None
    s=rows[i]["state"]
    n=s["active"]
    if not n:
        return None
    cfg=game["features"]["goal_kick_landing"]
    point,time=landing(rows,i,start,cfg)
    if not 1<=time<=30 or abs(point[0])>1 or abs(point[1])*54.4>33:
        return None
    me=xy(s["ours"][n])
    vx,vy=xy(s["ours_direction"][n])
    def gap(team,j):
        x,y=xy(s[team][j])
        a,b=xy(s[team+"_direction"][j])
        steps=min(time,3)
        return dist(point,(x+steps*a,y+steps*b))*54.4
    our=gap("ours",n)
    helper=min(gap("ours",j) for j,on in enumerate(s["ours_active"]) if on and j not in (0,n))
    their=min(gap("theirs",j) for j,on in enumerate(s["theirs_active"]) if on and j)
    if our>min(20,3+.80*time) or their>min(22,6+.9*time):
        return None
    cover=cfg["mode"]=="second_ball" and helper<=our+1 and helper<=min(10,2+time*.75)
    if not cover and (our>helper+3 or our>their+8):
        return None
    # Stand goal-side of the aerial challenge to collect a knockdown.
    gx,gy=-1-point[0],-point[1]
    length=max(.01,hypot(gx,gy))
    target=(point[0]+4*gx/(length*54.4),point[1]+4*gy/(length*54.4)) if cover else point
    aim=direction(target,(me[0]+1.8*vx,me[1]+1.8*vy))
    head=held_key(s)
    distance=54.4*dist(target,me)
    if distance<1.2 or aim=="5":
        key="x" if head else "5"
        instruction="hold the covered landing spot"
    elif aim==head:
        if distance>4.5 and "sprint" not in s["sticky"]:
            key="r"
            instruction="sprint on the current line"
        else:
            key="5"
            instruction="continue on the current line"
    else:
        key=aim
        instruction="move "+KEY_TO_ACTION[key].replace("_"," ")
    fs=game["features"].copy()
    del fs["goal_kick_landing"]
    normal=messages_at(dict(game,features=fs),i)[1]["content"]
    if "preference is " not in normal:
        return None
    original=normal.split("preference is ",1)[1][0]
    if original==key or key=="5" and (original==head or original=="r" and "sprint" in s["sticky"]):
        return None
    role=("A nearby teammate can challenge. Get goal-side for the second ball." if cover else
          "@ can compete for the dropping kick.")
    seconds="under half a second" if time<5 else "roughly one second" if time<15 else "roughly two seconds"
    prompt=(f"Their long goal kick drops in {seconds}. {role} "
            f"{original}={KEY_TO_ACTION[original].replace('_',' ')} | {key}={instruction}")
    return prompt,(original,key),dict(button=key,cover=cover,launch=start)


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["goal_kick_landing"]["system"]),
                dict(role="user",content=cue[0])]
