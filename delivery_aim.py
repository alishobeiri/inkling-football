"""Keep the intended return pass or cross aimed at the same teammate during the kick."""
from math import dist

from onside_passing import margin
from outlet_windup import windup
from passing_targets import held_key,receiver_on_heading,receivers
from phase_controls import keys_for,options
from possession_routes import cross_choices,recycled,rival_positions,read as route_read
from sampling_protocol import displayed_keys
from tactical_context import lane_gap,xy

SYSTEM=("You control @. The pass has already been requested and its heading can still change before "
        "foot contact. If the original teammate is free, hold the same aim until the ball leaves your foot. "
        "Choose one listed button.")

def pending(game,i):
    rows=game["decisions"];s=rows[i]["state"];n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n]:return None
    for j in range(i-1,max(-1,i-9),-1):
        r=rows[j];z=r["state"]
        if z["active"]!=n or z["possession"]!=[0,n] or z["mode"]!="normal" or z["score"]!=s["score"]:return None
        key=r["reply"]
        if key not in ("p","h","l","s"):continue
        if key not in ("p","h") or not windup([a["state"] for a in rows[j:i+1]],n):return None
        head=held_key(z)
        if not head or held_key(s)!=head:return None
        if any(held_key(a["state"])!=head for a in rows[j+1:i]):return None
        opening=route_read(game,j)
        tag=("back_pass" if key=="p" else "cross")
        if not opening or opening[3].get(key)!=tag:return None
        prev=rows[j-1]["state"] if j else None
        origin=recycled(z,prev,require_block=False) if key=="p" else cross_choices(z,prev)
        if not origin or key not in origin:return None
        who=origin[key][2]
        pitch=receivers(s,rows[i-1]["state"])
        target=receiver_on_heading(*pitch,head,.16 if key=="p" else .44)
        if target[0]!=who or margin(s,who)>0:return None
        rivals=rival_positions(s);end=target[1:]
        min_space=2.4 if key=="p" else 1.2
        if min(dist(end,p)*54.4 for world in rivals for p in world)<min_space:return None
        if key=="p" and min(lane_gap(pitch[:2],end,world)*54.4 for world in rivals)<1.6:return None
        return tag,head,who

def read(game,i):
    from player_context import messages_at
    rows=game["decisions"];fs=game["features"].copy();cfg=fs.pop("delivery_aim")
    fs["possession_routes"]=dict(mode=cfg["mode"],system=cfg["route_system"])
    parent=dict(game,features=fs)
    info=pending(parent,i)
    if not info:return route_read(parent,i)
    tag,head,who=info
    normal=messages_at(parent,i)[-1]["content"]
    controls=keys_for(*options(fs))
    keys=displayed_keys(normal,controls)
    if not keys:return None
    usual=normal.split("preference is ",1)[1][0] if "preference is " in normal else next(iter(keys))
    labels={k:controls[k].replace("_"," ") for k in keys}
    if all(k in (head,"5","r") for k in labels):return route_read(parent,i)
    labels["5"]="keep the same aim through ball contact"
    text=("Your short pass back" if tag=="back_pass" else "Your cross")+f" to #{who} is queued. The teammate is still free. "
    return text+" | ".join(f"{k}={v}" for k,v in sorted(labels.items())),usual,tuple(labels),{"5":"hold_delivery_aim"}

def briefing(game,i):
    x=read(game,i)
    return x[:3] if x else None

def messages(game,i):
    x=read(game,i)
    if x:
        cfg=game["features"]["delivery_aim"]
        system=cfg["system"] if "hold_delivery_aim" in x[3].values() else cfg["route_system"]
        return [dict(role="system",content=system),dict(role="user",content=x[0])]
