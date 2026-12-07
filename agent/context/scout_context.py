"""Features for estimating the consequences of candidate actions using development games only."""
from math import cos,hypot,pi,sin
import numpy as np
from tactical_context import KEYS,xy
from player_context import ACTION_KEYS,ACTIONS


def candidate_keys(text):
    body=text.split("\n",1)[0].split(". ",1)[-1]
    return list(dict.fromkeys(item.strip().split("=",1)[0] for item in body.split("|") if "=" in item))


def fixed_features(state):
    n=state["active"]
    x,y=xy(state["ours"][n]);bx,by=xy(state["ball"])
    us=np.asarray([xy(p) for i,p in enumerate(state["ours"]) if state["ours_active"][i] and i!=n],dtype=float)
    them=np.asarray([xy(p) for i,p in enumerate(state["theirs"]) if state["theirs_active"][i]],dtype=float)
    oppdist=np.hypot(them[:,0]-x,them[:,1]-y)
    nearest=them[oppdist.argmin()]
    ballgap=hypot(bx-x,by-y)
    held=next((key for key,a in zip(ACTION_KEYS[1:9], ACTIONS[1:9]) if a in state["sticky"]),None)
    h=KEYS.index(held)*pi/4 if held in list(KEYS) else None
    vx,vy=xy(state["ball_direction"])
    side,owner=state["possession"]
    tvx,tvy=xy(state["theirs_direction"][owner]) if side==1 else (0,0)
    features=[x,y,abs(y),bx,by,abs(by),bx-x,by-y,ballgap,vx,vy,state["ball"][2],side,
              float(n==0),float("sprint" in state["sticky"]),cos(h) if h is not None else 0,
              sin(h) if h is not None else 0,nearest[0]-x,nearest[1]-y,float(oppdist.min()),tvx,tvy,
              float(np.hypot(them[:,0]-bx,them[:,1]-by).min()),float(np.hypot(us[:,0]-bx,us[:,1]-by).min()),
              float(them[0,0]),float(them[0,1]),float(side==0 and owner==n)]
    return features,(x,y),them,us,h


def action_features(base, key):
    features,(x,y),them,us,h=base
    ang=KEYS.index(key)*pi/4 if key in KEYS else h
    dx=cos(ang) if ang is not None else 0
    dy=sin(ang) if ang is not None else 0
    tx,ty=them[:,0]-x,them[:,1]-y;ux,uy=us[:,0]-x,us[:,1]-y
    ahead=tx*dx+ty*dy; across=np.abs(tx*dy-ty*dx)
    fwd=(ahead>0)&(ahead<.24); close=(ahead>0)&(across<.065)
    teammate_ahead=ux*dx+uy*dy; in_cone=(teammate_ahead>.03)&(np.abs(ux*dy-uy*dx)<.42*teammate_ahead)
    return features+[dx,dy,float(across[fwd].min()) if fwd.any() else .4,
                     float(ahead[close].min()) if close.any() else 1.,
                     float(teammate_ahead[in_cone].min()) if in_cone.any() else 1.5,
                     float(key in KEYS),float(key=="p"),float(key=="l"),float(key=="h"),
                     float(key=="s"),float(key=="t"),float(key=="r"),float(key=="R"),float(key=="5")]
