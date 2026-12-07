"""Estimate a reference defensive movement from the visible state at a turnover."""
from math import dist

import numpy as np

from passing_targets import held_key
from player_context import ACTION_KEYS
from recovery_examples import MIRROR,geometry
from recovery_sequence import preference
from short_pass_projection import UNIT
from shot_preparation import metres
from tactical_context import direction


def inputs(s,age):
    x,flip,(carrier,me,run,velocity,_,_)=geometry(s,age)
    sign=-1 if flip else 1
    ball=np.array(metres(s["ball"]))
    bv=metres(s["ball_direction"])
    nearest=sorted((dist(carrier,metres(p)),j,metres(p)) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"]))
                   if on and j not in (0,s["active"]))
    closest=nearest[0][2]
    unit=UNIT.get(held_key(s),(0.,0.))
    role=s["ours_roles"][s["active"]]
    x.extend([ball[0]-carrier[0],sign*(ball[1]-carrier[1]),bv[0],sign*bv[1],
              (closest[0]-carrier[0])/7,sign*(closest[1]-carrier[1])/7,unit[0],sign*unit[1],
              int("sprint" in s["sticky"]),int(role in (1,2,3,4)),int(role in (5,6,7,8))])
    toward=direction(carrier+3*run,me+velocity)
    key=MIRROR[toward] if flip and toward in UNIT else toward
    prior=np.array([.9*np.dot(UNIT[k],UNIT[key]) if k in UNIT and key in UNIT else
                    0. if k in UNIT else -18. for k in ACTION_KEYS],dtype=np.float32)
    return x,prior,flip


def estimates(s,age,params):
    x,p,flip=inputs(s,age)
    logits=preference(np.array([x],dtype=np.float32),p[None,:],params)[0]
    return {(MIRROR[k] if flip else k):float(logits[i]) for i,k in enumerate(ACTION_KEYS) if k in UNIT}
