"""Describe a pending defensive pass while its original outlet is still open."""
from math import dist,hypot

from onside_passing import margin
from passing_targets import held_key,receiver_on_heading,receivers
from player_context import KEY_TO_ACTION
from tactical_context import lane_gap,xy

POWER={"p":.16,"l":.38,"h":.44}


def windup(states,shirt):
    first=states[0]
    for previous,current in zip(states,states[1:]):
        if (current["active"]!=shirt or current["possession"]!=[0,shirt]
                or current["mode"]!="normal" or current["score"]!=first["score"]):
            return False
        new=xy(current["ball_direction"])
        if hypot(*new)*544>7 and dist(new,xy(previous["ball_direction"]))*544>5:
            return False
    return True


def open_target(rows,i,key,aim):
    s=rows[i]["state"]
    x,y,players=receivers(s,rows[i-1]["state"] if i else None)
    n,a,b=receiver_on_heading(x,y,players,aim,POWER[key])
    if not n or a<=x or margin(s,n)>-.75:
        return None
    opponents=[(xy(p),xy(v)) for p,v,on in zip(s["theirs"],s["theirs_direction"],s["theirs_active"]) if on]
    for t in (0,4):
        positions=[(ox+t*vx,oy+t*vy) for (ox,oy),(vx,vy) in opponents]
        if min(dist((a,b),p) for p in positions)*54.4<3.2 or lane_gap((x,y),(a,b),positions)*54.4<2.0:
            return None
    return n


def pending(rows,i):
    now=rows[i]["state"]
    n=now["active"]
    aim=held_key(now)
    if not n or not aim or now["mode"]!="normal" or now["possession"]!=[0,n] or now["ball"][0]>=0:
        return None
    for j in range(i-1,max(-1,i-7),-1):
        r=rows[j]
        s=r["state"]
        if (s["active"]!=n or s["possession"]!=[0,n] or s["mode"]!="normal" or s["score"]!=now["score"]
                or held_key(s)!=aim or s["ball"][0]>=0):
            return None
        k=r["reply"]
        if k not in POWER:
            if k=="s":
                return None
            continue
        for old in reversed(rows[max(0,j-6):j]):
            if old["state"]["possession"]!=[0,n] or old["state"]["mode"]!="normal":
                break
            if old["reply"] in ("p","l","h","s"):
                return None
        if not windup([v["state"] for v in rows[j:i+1]],n):
            return None
        target=open_target(rows,j,k,aim)
        if target is not None and open_target(rows,i,k,aim)==target:
            return dict(aim=aim,target=target,kick=k,age=i-j)
        return None


def messages(game,i):
    f=pending(game["decisions"],i)
    if not f:
        return None
    settings=game["features"]["outlet_windup"]
    if settings.get("directions_only"):
        from phase_controls import keys_for,options as control_options
        from player_context import messages_at
        from sampling_protocol import displayed_keys
        from tactical_context import KEYS
        fs=game["features"].copy()
        del fs["outlet_windup"]
        base=messages_at(dict(game,features=fs),i)
        keys=displayed_keys(base[1]["content"],keys_for(*control_options(fs)))
        if any(k not in KEYS+"5x" for k in keys) or not any(k in KEYS+"x" and k!=f["aim"] for k in keys):
            return None
        labels=dict(keys)
        labels[f["aim"]]="keep aiming at the same outlet through ball contact"
        options=" | ".join(f"{k}={v.replace('_',' ')}" for k,v in labels.items())
        text=(f"@ has already pressed {KEY_TO_ACTION[f['kick']].replace('_',' ')} in our half. "
              f"Your original passing lane toward our #{f['target']} is still open. "+options)
        return [dict(role="system",content=settings["system"]),dict(role="user",content=text)]
    from demonstration_context import measurements
    from demonstration_scout import scores,weights
    from player_context import ACTION_KEYS
    rows=game["decisions"]
    cfg=game["features"]["demonstration_scout"]
    order=scores(measurements(rows[i]["state"],rows[max(0,i-4):i]),weights(cfg["path"],cfg["sha256"])).argsort()[::-1]
    from action_availability import inactive_buttons
    excluded=inactive_buttons(rows[i]["state"])|{f["aim"]}
    usual=next(ACTION_KEYS[j] for j in order if ACTION_KEYS[j] not in excluded)
    options={f["aim"]:"hold the original aim through ball contact",usual:KEY_TO_ACTION[usual].replace("_"," ")}
    prompt=(f"@ has already requested a {KEY_TO_ACTION[f['kick']].replace('_',' ')}. The ball is still at your feet. "
            f"Your original aim leads toward our #{f['target']} in a clear forward lane. "
            +" | ".join(f"{k}={options[k]}" for k in ACTION_KEYS if k in options))
    return [dict(role="system",content=settings["system"]),dict(role="user",content=prompt)]
