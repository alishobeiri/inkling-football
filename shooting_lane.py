"""Anticipate a goalbound release from the visible carrier, keeper and defensive line."""
from math import hypot

import numpy as np

from tactical_context import xy

GUIDE=("You control @. Protect the left goal. A shot warning means the carrier's position, movement and "
       "the defensive line resemble positions before a fast shot. Keep the likely shooting lane covered. "
       "A brief press is an option if you can reach the ball. Choose one displayed button.")


def metres(p):
    x,y=xy(p)
    return 54.4*x,54.4*y


def eligible(s):
    side,c=s["possession"]
    x,y=s["ball"][:2]
    return (s["mode"]=="normal" and side==1 and c>0 and 3<54.4*(1+x)<41
            and abs(83.6*y)<27 and s["ball"][2]<1.65)


def features(s):
    bx,by=metres(s["ball"])
    sign=-1 if by<0 else 1
    carrier=s["possession"][1]
    rx,ry=metres(s["theirs"][carrier])
    vx,vy=metres(s["theirs_direction"][carrier])
    ux,uy=metres(s["ball_direction"])
    gx,gy=metres(s["ours"][0])
    kx,ky=metres(s["ours_direction"][0])
    depth=bx+54.4
    common=[depth,by*sign,vx,vy*sign,bx-rx,(by-ry)*sign,ux,uy*sign,s["ball"][2],
            gx+54.4,gy*sign,kx,ky*sign,gx-bx,(gy-by)*sign]
    opponents=[]
    for j,(p,v,on) in enumerate(zip(s["ours"],s["ours_direction"],s["ours_active"])):
        if on and j:
            x,y=metres(p)
            dx,dy=metres(v)
            opponents.append((hypot(x-bx,y-by),x,y,dx,dy))
    for gap,x,y,dx,dy in sorted(opponents)[:3]:
        common.extend((gap,x-bx,(y-by)*sign,dx,dy*sign))
    for post in (-3.3,0.,3.3):
        py=post*sign
        distance=35.
        for _,x,y,_,_ in opponents:
            along=(bx-x)/max(depth,.01)
            if .02<along<1.:
                distance=min(distance,abs((by+along*(py-by))-y))
        common.append(distance)
    return np.asarray(common,dtype=np.float32)


def predictions(x,params):
    v=np.clip((x-params["mean"])/params["scale"],-6,6)
    for i in range(2):
        v=np.maximum(0.,v@params[f"w{i}"]+params[f"b{i}"])
    z=v@params["w2"]+params["b2"]
    return 1/(1+np.exp(-np.clip(z[...,0],-25,25))),np.clip(z[...,1]*4,-4.5,4.5)


def cue(s,config):
    from opponent_receiver import weights
    from passing_targets import held_key
    from tactical_context import direction
    if not s["active"] or not eligible(s):
        return None
    bx,by=metres(s["ball"])
    n=s["active"]
    mx,my=metres(s["ours"][n])
    vx,vy=metres(s["ours_direction"][n])
    separation=hypot(mx-bx,my-by)
    if separation>15.:
        return None
    pr,aim=predictions(features(s),weights(config["path"],config["sha256"]))
    if pr<config["threshold"]:
        return None
    gy=float(aim)*(1 if by>=0 else -1) if config["use_aim"] else 0.
    end=(-54.4,gy)
    length=hypot(end[0]-bx,gy-by)
    ux,uy=(end[0]-bx)/length,(gy-by)/length
    # Choose the closest blocking point between the ball and the keeper.
    along=(mx+1.5*vx-bx)*ux+(my+1.5*vy-by)*uy
    along=max(min(1.7,.4*length),min(along,min(10.,.65*length)))
    target=(bx+along*ux,by+along*uy)
    distance=hypot(target[0]-mx,target[1]-my)
    helpers=[metres(p) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if on and j not in (n,0)]
    cover=any(1.0<(x-bx)*ux+(y-by)*uy<length-2 and abs((x-bx)*uy-(y-by)*ux)<3. for x,y in helpers)
    others=min(hypot(x-bx,y-by) for x,y in helpers)
    if config["mode"]=="press":
        if separation>6.5 or separation>others+1.5 or (not cover and mx>bx+2):
            return None
        key="c"
    else:
        if distance>9 or cover and separation>others+3:
            return None
        head=held_key(s)
        key=direction(target,(mx+1.5*vx,my+1.5*vy))
        if distance<1.15 or key=="5":
            key="x" if head else "5"
        elif key==head:
            key="r" if distance>4 and "sprint" not in s["sticky"] else "5"
    return dict(button=key,cover=cover,gap=separation,aim=gy,depth=bx+54.4)


def briefing(game,i):
    from player_context import KEY_TO_ACTION,messages_at
    from passing_targets import held_key
    rows=game["decisions"]
    s=rows[i]["state"]
    cfg=game["features"]["shooting_lane"]
    info=cue(s,cfg)
    if cfg["mode"]=="press" and "pressure" in s["sticky"]:
        start=next((j for j in range(i-1,max(-1,i-7),-1) if rows[j].get("reply")=="c"),None)
        if (not info or start is None or i-start>=5 or s["active"]!=rows[start]["state"]["active"]
                or s["possession"]!=rows[start]["state"]["possession"]):
            return "The challenge has ended. C=release player pressure",("C",),dict(phase="release")
        return "The shooter is still within reach. 5=keep pressing | C=release player pressure",("5","C"),dict(phase="hold")
    if info is None:
        return None
    if cfg["mode"]=="press" and any(r.get("reply")=="c" and r["state"]["possession"]==s["possession"]
                                    for r in rows[max(0,i-12):i]):
        return None
    fs=game["features"].copy()
    del fs["shooting_lane"]
    normal=messages_at(dict(game,features=fs),i)[1]["content"]
    if "preference is " not in normal:
        return None
    original=normal.split("preference is ",1)[1][0]
    k=info["button"]
    if k==original or k=="5" and (original==held_key(s) or original=="r" and "sprint" in s["sticky"]):
        return None
    screen="A teammate covers the shooting lane." if info["cover"] else "Their shooting lane is open."
    note=("press the carrier before the shot" if k=="c" else
          "stop in the shooting lane" if k=="x" else "stay on the blocking route" if k=="5" else
          "sprint into the shooting lane" if k=="r" else f"move {KEY_TO_ACTION[k].replace('_',' ')} to block")
    text=(f"Their carrier is shaping to shoot, {5*round(info['depth']/5)} m from our goal line. "
          f"@ is {round(info['gap'])} m away. {screen} {original}={KEY_TO_ACTION[original].replace('_',' ')} | {k}={note}")
    return text,(original,k),dict(phase="challenge",**info)


def messages(game,i):
    c=briefing(game,i)
    if c:
        return [dict(role="system",content=game["features"]["shooting_lane"]["system"]),dict(role="user",content=c[0])]
