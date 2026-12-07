"""Offer a square or backward pass from a wide final-third position to an onside teammate."""
from math import dist

from onside_passing import margin
from passing_targets import held_key,receiver_on_heading,receivers
from phase_controls import keys_for,options
from sampling_protocol import displayed_keys
from tactical_context import direction,lane_gap,xy


def route(rows,i):
    s=rows[i]["state"]
    n=s["active"]
    if (not n or s["mode"]!="normal" or s["possession"]!=[0,n] or s["score"][0]<=s["score"][1]
            or s["ball"][0]<.50 or abs(s["ball"][1])*83.6<13):
        return None
    x,y,targets=receivers(s,rows[i-1]["state"] if i else None)
    rivals=[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    advancing=[(a+3*u,b+3*v) for (a,b),(u,v) in ((xy(p),xy(w)) for p,w,on in
                 zip(s["theirs"],s["theirs_direction"],s["theirs_active"]) if on)]
    choices=[]
    for j,px,py in targets:
        if (not j or not .34<=px<=x+.025 or abs(y)-abs(py)<.075 or margin(s,j)>-.25 or
                not 6<=dist((x,y),(px,py))*54.4<=27):
            continue
        aim=direction((px,py),(x,y))
        if receiver_on_heading(x,y,targets,aim,.16)[0]!=j:
            continue
        space=min(dist((px,py),q)*54.4 for q in rivals+advancing)
        lane=min(lane_gap((x,y),(px,py),positions)*54.4 for positions in (rivals,advancing))
        if space<3.3 or lane<1.8:
            continue
        value=min(8,space)+min(8,lane)+px*1.5-abs(py)*2
        choices.append((value,j,aim))
    if not choices:
        return None
    _,target,aim=max(choices)
    return dict(target=target,aim=aim,aligned=held_key(s)==aim)


def briefing(game,i):
    from player_context import messages_at
    rows=game["decisions"]
    f=route(rows,i)
    if f is None:
        return None
    fs=game["features"].copy()
    cfg=fs.pop("wing_cutback")
    controls=keys_for(*options(fs))
    usual=messages_at(dict(game,features=fs),i)[-1]["content"]
    labels={k:controls[k].replace("_"," ") for k in displayed_keys(usual,controls)}
    if f["aligned"]:
        k="p"
        labels[k]="short cutback to the open inside teammate"
        read="Your current aim finds the teammate."
    else:
        k=f["aim"]
        labels[k]="turn "+controls[k].replace("_"," ")+" toward the inside teammate"
        read="Change aim first if you want the cutback."
    text=("Leading. You have the ball wide in the final third. An onside teammate is square or behind you, "
          "closer to goal's centre line, with a clear ground lane. "+read+" "+
          " | ".join(key+"="+labels[key] for key in sorted(labels)))
    return [dict(role="system",content=cfg["system"]),dict(role="user",content=text)],f


def messages(game,i):
    found=briefing(game,i)
    return found[0] if found else None
