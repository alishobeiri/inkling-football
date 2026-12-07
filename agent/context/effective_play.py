"""Rank distinct control effects using the nearby players, recent ball movement and held buttons."""
from math import hypot

import numpy as np

from action_availability import INDEX, held_buttons, inactive_buttons, ranked_scores
from demonstration_scout import weights
from player_context import ACTION_KEYS, KEY_TO_ACTION
from recent_play import field_input, logits


def field_vector(rows,index):
    s=rows[index]["state"]
    bx,by=s["ball"][:2]
    values=[]
    for team in ("ours","theirs"):
        nearby=[]
        for i,(point,on) in enumerate(zip(s[team],s[team+"_active"])):
            if not on or i==0 or (team=="ours" and i==s["active"]):
                continue
            x,y=(point[0]-bx)*54.4,(point[1]-by)*83.6
            dx,dy=s[team+"_direction"][i][:2]
            nearby.append((hypot(x,y),i,(x,y,54.4*dx,83.6*dy)))
        entries=[p for _,_,p in sorted(nearby)[:4]]
        for p in entries+[(0.,0.,0.,0.)]*(4-len(entries)):
            values.extend(p)
        gx,gy=s[team][0]
        values.extend(((gx-bx)*54.4,(gy-by)*83.6))
    return np.concatenate((field_input(rows,index,True),np.asarray(values,np.float32)))


def equivalent_to_hold(s):
    keys={"5",*held_buttons(s)}
    keys.update(k for k in inactive_buttons(s) if k in ("R","D","x"))
    return np.asarray([k in keys for k in ACTION_KEYS])


def effect_prior(native,hold):
    """Combine probability assigned to keys that produce the same controller state."""
    masked=np.where(hold,native,-np.inf)
    peak=masked.max(axis=-1,keepdims=True)
    total=(peak+np.log(np.exp(masked-peak).sum(axis=-1,keepdims=True)))[...,0]
    result=np.where(hold,-30.,native)
    result[...,0]=total
    return result


def distinct_ranking(native,effects,s,hold):
    # The option Inkling reads retains a native name observed in actual play.
    native=ranked_scores(s,native,"engine")
    representative=int(np.argmax(np.where(hold,native,-np.inf)))
    ranked=ranked_scores(s,effects,"engine")
    ranked[hold]=-np.inf
    ranked[representative]=effects[0]
    return ranked


def messages(game,index):
    fs=game["features"];cfg=fs["effective_play"];rows=game["decisions"];s=rows[index]["state"]
    side,owner=s["possession"]
    if s["mode"]!="normal" or (cfg["scope"]=="attack" and side!=0) or (cfg["scope"]=="defense" and side==0):
        from concession_risk import messages as usual
        return usual(game,index)
    x=field_vector(rows,index)
    info=fs["demonstration_scout"];base=weights(info["path"],info["sha256"])
    prior=logits(x[:len(base["mean"])],base)
    model=weights(cfg["path"],cfg["sha256"])
    native_delta,effect_delta=np.split(logits(x,model),2)
    hold=equivalent_to_hold(s)
    native=prior+cfg["weight"]*native_delta
    if cfg["target"]=="native":
        ranked=ranked_scores(s,native,"engine")
    else:
        effects=effect_prior(prior,hold)+cfg["weight"]*effect_delta
        ranked=distinct_ranking(native,effects,s,hold)
    a,b=np.argsort(-ranked)[:2]
    first,second=ACTION_KEYS[a],ACTION_KEYS[b]
    phase="our carrier" if side==0 and owner==s["active"] else "support" if side==0 else "their carrier" if side==1 else "loose ball"
    strength="clear" if ranked[a]-ranked[b]>1 else "slight"
    text=(f"Phase {phase}. From past demonstrations, the {strength} preference is "
          f"{first}={KEY_TO_ACTION[first].replace('_',' ')}. Alternative {second}={KEY_TO_ACTION[second].replace('_',' ')}.")
    return [dict(role="system",content=game["system_prompt"]),dict(role="user",content=text)]
