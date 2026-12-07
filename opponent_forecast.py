"""Forecast the ball's position from visible player locations and motion."""
from functools import lru_cache
from hashlib import sha256
from math import hypot
from pathlib import Path
import numpy as np

from tactical_context import xy

SCALE=54.4
HORIZONS=(4,8,14)
ROOT=Path(__file__).resolve().parent


def encode(s):
    bx,by=xy(s["ball"]);vx,vy=xy(s["ball_direction"])
    sign=1 if by>=0 else -1
    side,owner=s["possession"];n=s["active"]
    v=[bx*SCALE,by*sign*SCALE,s["ball"][2],vx*SCALE,vy*sign*SCALE,s["ball_direction"][2],float(side==1)]
    def player(team,i):
        x,y=xy(s[team][i]);dx,dy=xy(s[team+"_direction"][i])
        return [(x-bx)*SCALE,(y-by)*sign*SCALE,dx*SCALE,dy*sign*SCALE]
    v.extend(player("ours",n))
    v.extend(player("ours",0))
    v.extend(player("theirs",owner) if side==1 else [0.]*4)
    for team in ("ours","theirs"):
        people=[i for i,on in enumerate(s[team+"_active"]) if on and i!=0]
        people.sort(key=lambda i:hypot(s[team][i][0]-bx,xy(s[team][i])[1]-by))
        for i in range(5):
            v.extend(player(team,people[i]) if i<len(people) else [0.]*4)
    return np.asarray(v,dtype=np.float32),sign


@lru_cache(maxsize=2)
def parameters(path,signature):
    full=ROOT/path
    if sha256(full.read_bytes()).hexdigest()!=signature:
        raise ValueError("The ball forecast weights changed")
    with np.load(full,allow_pickle=False) as a:
        return dict(a)


def predict(x,model):
    z=np.clip((x-model["mean"])/model["scale"],-8,8)
    for i in range(3):
        z=np.maximum(0,z@model[f"w{i}"]+model[f"b{i}"])
    return (z@model["w3"]+model["b3"])*model["out_scale"]


def destination(s,cfg,horizon):
    inp,sign=encode(s)
    i=HORIZONS.index(horizon)
    dx,dy=predict(inp,parameters(cfg["path"],cfg["sha256"]))[2*i:2*i+2]
    bx,by=xy(s["ball"])
    return (max(-1,min(1,bx+float(dx)/SCALE)),
            max(-.65,min(.65,by+sign*float(dy)/SCALE)))
