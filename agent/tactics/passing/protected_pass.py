"""Compare playing a dangerous pass now with turning or using a support player."""
from math import dist

from onside_passing import margin
from opponent_receiver import weights
from pass_counter_risk import POWER,pass_facts,predictions,ready
from passing_targets import held_key,receiver_on_heading,receivers
from tactical_context import KEYS,direction,lane_gap,xy
from turnover_steps import VECTORS


def support(s,prev):
    x,y,targets=receivers(s,prev)
    opponents=[(xy(p),xy(v)) for p,v,on in zip(s["theirs"],s["theirs_direction"],s["theirs_active"]) if on]
    rivals=[p for p,_ in opponents]
    future=[(a+4*u,b+4*v) for (a,b),(u,v) in opponents]
    choices=[]
    for head in KEYS:
        n,px,py=receiver_on_heading(x,y,targets,head,.16)
        end=px,py
        length=dist((x,y),end)*54.4
        if (direction(end,(x,y))!=head or margin(s,n)>-.75 or not 4<length<=25 or
                n==0 and (length>18 or px<-.95 or abs(py)<.06)):
            continue
        room=min(dist(end,p)*54.4 for p in future+rivals)
        lane=min(lane_gap((x,y),end,positions)*54.4 for positions in (future,rivals))
        if room<3.2 or lane<2.0:
            continue
        advance=(px-x)*54.4
        # Favour a return across a short, clear lane. An isolated back pass in
        # front of goal carries a higher cost than moving the ball out wide.
        value=min(room,9)*.65+min(lane,7)+min(advance,12)*.11-.14*length
        value+=.85*(head==held_key(s))+.10*(abs(py)-abs(y))*54.4-2.5*(n==0)
        choices.append((value,head,n))
    return max(choices,default=None)


def turn(s):
    n=s["active"]
    x,y=xy(s["ours"][n])
    u,v=xy(s["ours_direction"][n])
    rivals=[(xy(p),xy(w)) for p,w,on in zip(s["theirs"],s["theirs_direction"],s["theirs_active"]) if on]
    best=None
    for k in KEYS:
        dx,dy=VECTORS[k]
        dest=(x+1.5*u+.05*dx,y+1.5*v+.05*dy)
        if dest[0]<-.97 or dest[0]>.98 or abs(dest[1])*54.4>33:
            continue
        space=min(dist(dest,(a+3*p,b+3*q))*54.4 for (a,b),(p,q) in rivals)
        score=min(8.,space)+.45*dx+.38*(abs(dest[1])-abs(y))*54.4
        if x<-.65 and dx<0 and abs(dest[1])<.22:
            score-=3
        item=(score,k)
        if best is None or item>best:
            best=item
    return best[1] if best else None


def evidence(rows,i,key,config):
    if key not in POWER or not ready(rows,i):
        return None
    vec,info=pass_facts(rows,i,key)
    _,danger,attack=predictions(vec,weights(config["path"],config["sha256"]))
    if danger<config["threshold"] or attack>danger+.06:
        return None
    s=rows[i]["state"]
    alt=support(s,rows[i-1]["state"] if i else None)
    return dict(usual=key,receiver=info["receiver"],room=info["room"],lane=info["lane"],
                cover=info["cover"],runners=info["runners"],danger=float(danger),upside=float(attack),
                turn=turn(s),outlet=alt[2] if alt else None,aim=alt[1] if alt else None)


def next_button(mode,s,prev,origin,info,age,kick):
    if s["mode"]!="normal" or s["score"]!=origin["score"] or s["active"]!=origin["active"] or s["possession"]!=origin["possession"]:
        return None
    if mode=="turn":
        if age==0:
            return info["turn"]
        return "5" if age<=2 and info["turn"]==held_key(s) else None
    if kick is not None:
        return ("5" if held_key(s)==info["aim"] else info["aim"]) if age-kick<=5 else None
    if not info["aim"] or age>1:
        return None
    fresh=support(s,prev)
    if not fresh or fresh[2]!=info["outlet"] or fresh[1]!=info["aim"]:
        return None
    return info["aim"] if age==0 and held_key(s)!=info["aim"] else "p" if held_key(s)==info["aim"] else None
