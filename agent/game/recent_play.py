"""Rank the next native control using recent observed movement and executed buttons."""
import numpy as np
from action_availability import ranked_scores

from demonstration_context import measurements
from demonstration_scout import weights
from player_context import ACTION_KEYS, KEY_TO_ACTION
from tactical_context import xy

LAGS=(1,3,7)
HISTORY_FIELDS=(
    "we own ball","opponent owns ball","@ owns ball","open play","sprint held",
    "@ upfield from centre","@ below centre","ball upfield from centre","ball below centre",
    "ball forward speed","ball downward speed","@ forward speed","@ downward speed","ball height",
)


def movement(s):
    side,holder=s["possession"];n=s["active"]
    pos=xy(s["ours"][n]);ball=xy(s["ball"]);velocity=xy(s["ball_direction"]);run=xy(s["ours_direction"][n])
    return [side==0,side==1,side==0 and holder==n,s["mode"]=="normal","sprint" in s["sticky"],
            *[round(v*54.4,2) for point in (pos,ball,velocity,run) for v in point],round(s["ball"][2],2)]


def field_input(rows,index,history):
    s=rows[index]["state"];f=measurements(s,rows[max(0,index-4):index])
    values=list(f.values())
    if history:
        for lag in LAGS:
            row=rows[max(0,index-lag)]
            values.extend(movement(row["state"]))
            values.extend(float(index>=lag and row.get("reply")==k) for k in ACTION_KEYS)
    return np.asarray(values,dtype=np.float32)


def logits(x,net):
    z=np.clip((x-net["mean"])/net["scale"],-8.,8.)
    for i in range(3):
        z=np.maximum(0,z@net[f"w{i}"]+net[f"b{i}"])
    return z@net["w3"]+net["b3"]


def messages(game,index):
    rows=game["decisions"];s=rows[index]["state"];cfg=game["features"]["recent_play"]
    side,owner=s["possession"];scope=cfg["scope"]
    attacking=side==0
    if s["mode"]!="normal" or (scope=="attack" and not attacking) or (scope=="defense" and attacking):
        from concession_risk import messages as ordinary
        return ordinary(game,index)
    x=field_input(rows,index,cfg["history"]);old=game["features"]["demonstration_scout"]
    base=weights(old["path"],old["sha256"])
    prior=logits(x[:len(base["mean"])],base)
    residual=logits(x,weights(cfg["path"],cfg["sha256"]))
    v=prior+cfg["weight"]*residual
    v=ranked_scores(s,v,game["features"].get("action_availability"))
    a,b=np.argsort(-v)[:2];first,second=ACTION_KEYS[a],ACTION_KEYS[b]
    phase="our carrier" if side==0 and owner==s["active"] else "their carrier" if side==1 else "loose ball" if side==-1 else "support"
    strength="clear" if v[a]-v[b]>1 else "slight"
    text=(f"Phase {phase}. From past demonstrations, the {strength} preference is "
          f"{first}={KEY_TO_ACTION[first].replace('_',' ')}. Alternative {second}={KEY_TO_ACTION[second].replace('_',' ')}.")
    return [dict(role="system",content=game["system_prompt"]),dict(role="user",content=text)]
