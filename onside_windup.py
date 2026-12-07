"""Recheck a queued pass while its direction can still be changed before contact."""
from math import dist, hypot

from moving_offside import projection
from offside_guard import SYSTEM as BASE_SYSTEM
from onside_passing import POWER, margin
from passing_targets import held_key, receivers, receiver_on_heading
from phase_controls import keys_for, options
from sampling_protocol import MENU_SUFFIX, displayed_keys
from tactical_context import KEYS, direction, lane_gap, xy

SYSTEM = (BASE_SYSTEM.removesuffix(MENU_SUFFIX) + " A pass can still be winding up while the ball "
          "rolls just ahead of @. If the runner will cross the line before contact, redirect the "
          "queued pass early and keep the new aim through the kick." + MENU_SUFFIX)


def pending(rows, i):
    s = rows[i]["state"]
    n = s["active"]
    if (s["mode"] != "normal" or s["possession"] not in ([0,n],[-1,-1]) or sum(s["theirs_active"]) < 2
            or dist(xy(s["ball"]),xy(s["ours"][n]))*54.4 > 4.5):
        return None
    # A brief dribble touch can register as loose while the original button is still queued.
    for j in range(i-1,max(-1,i-18),-1):
        r=rows[j]
        z=r["state"]
        after=rows[j+1]["state"]
        if z["active"]!=n or z["score"]!=s["score"] or z["mode"]!="normal" or z["possession"] not in ([0,n],[-1,-1]):
            break
        v=xy(after["ball_direction"])
        if after["possession"][0]==-1 and hypot(*v)*54.4>1 and dist(v,xy(z["ball_direction"]))*54.4>.55:
            break
        k=r.get("reply")
        if k=="s":
            break
        if k in POWER and z["possession"]==[0,n] and held_key(z):
            return k, held_key(z)
    return None


def reading(rows, i):
    queued = pending(rows, i)
    if not queued:
        return None
    key, original = queued
    s=rows[i]["state"]
    pitch=receivers(s,rows[i-1]["state"])
    if not pitch[2]:
        return None
    target=receiver_on_heading(*pitch, original, POWER[key])[0]
    # Allow time to change the aiming input before the engine locks the touch animation.
    if max(margin(s,target),projection(s,target,6))<=0:
        return None
    x,y,_=pitch
    rivals=[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    choices=[]
    for aim in KEYS:
        if aim==original:continue
        n,px,py=receiver_on_heading(*pitch,aim,POWER[key])
        if n==target or direction((px,py),(x,y))!=aim or max(margin(s,n),projection(s,n,6))>-.5:
            continue
        length=dist((x,y),(px,py))*54.4
        room=min(dist((px,py),p) for p in rivals)*54.4
        lane=lane_gap((x,y),(px,py),rivals)*54.4
        if 3<=length<=38 and room>=3 and lane>=1.8 and not (key=="h" and px<x-.035):
            value=min(room,8)+min(lane,6)+.08*(px-x)*54.4-.05*length
            choices.append((value,aim,n))
    if not choices:
        return None
    best=sorted(choices, reverse=True)
    head=held_key(s)
    safe_head=next((n for _,a,n in best if a==head),None)
    if safe_head is not None:
        labels={"5":f"keep the pass aimed at onside #{safe_head}",head:f"hold the direction toward #{safe_head}"}
    else:
        labels={a:f"redirect the pass toward onside #{n}" for _,a,n in best[:2]}
    obs=f"Pass winding up. The original runner #{target} risks offside at contact. "
    return obs+" | ".join(f"{k}={v}" for k,v in labels.items()),tuple(labels)


def briefing(game,i):
    from player_context import messages_at
    cue=reading(game["decisions"],i)
    if not cue:return None
    fs=game["features"].copy()
    fs.pop("onside_windup")
    normal=messages_at(dict(game,features=fs),i)[-1]["content"]
    keys=displayed_keys(normal,keys_for(*options(fs)))
    usual=normal.split("preference is ",1)[1][0] if "preference is " in normal else next(iter(keys))
    return cue[0],usual,cue[1]


def messages(game,i):
    cue=reading(game["decisions"],i)
    if cue:
        return [dict(role="system",content=game["features"]["onside_windup"]["system"]),dict(role="user",content=cue[0])]
