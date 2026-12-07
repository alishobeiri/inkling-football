"""Rank the possible native short-pass targets when movement and heading disagree at first touch."""
from math import dist, hypot
import numpy as np

from native_pass_target import geometry
from moving_offside import projection
from onside_passing import margin
from player_context import ROLES
from receipt_outlet import read
from sampling_protocol import displayed_keys
from hard_first_touch import LABELS
from short_pass_projection import UNIT,projected
from shot_preparation import metres


def route_features(rows,i,key,nominal):
    state=rows[i]["state"];n=state["active"]
    original,mask,_,_=geometry(rows,i,"p")
    start=metres(state["ball"]);velocity=metres(state["ours_direction"][n])
    vec=UNIT.get(key,velocity);length=max(.01,hypot(*vec))
    ux,uy=vec[0]/length,vec[1]/length
    team=np.zeros((len(mask),8))
    for j in np.flatnonzero(mask):
        target=projected(state,"ours",j,4)
        dx,dy=target[0]-start[0],target[1]-start[1]
        d=max(.1,hypot(dx,dy))
        team[j]=[int(nominal==j), (dx*ux+dy*uy)/d, abs(dx*uy-dy*ux)/d,
                 dist(target,(start[0]+8*ux,start[1]+8*uy))/40,dx/d,
                 int(state["ours_roles"][j]==9),int(j==0),int(key in UNIT)*(dx*ux+dy*uy)/d]
    return np.column_stack([original[:,:14],team]),mask


def describe_options(rows,i,key,text,model):
    info=read(rows,i,key);s=rows[i]["state"]
    matrix,mask=route_features(rows,i,key,info["f"]["passing"]["shirt"])
    logits=np.clip((matrix-model["mean"])/model["scale"],-5,5)@np.asarray(model["weights"])
    logits[~mask]=-1e6
    odds=np.exp(logits-logits.max());odds/=odds.sum()
    order=np.argsort(-odds)
    selected=order[:1] if odds[order[0]]>=.8 else order[:2]
    origin=metres(s["ball"])
    opponents=[n for n,on in enumerate(s["theirs_active"]) if on]
    routes=[]
    for shirt in selected:
        q=projected(s,"ours",shirt,4);dx,dy=q[0]-origin[0],q[1]-origin[1]
        travel=min(20,hypot(dx,dy)/1.6)
        lane=min(dist((origin[0]+f*dx,origin[1]+f*dy),projected(s,"theirs",j,2+travel*f))
                 for f in (.15,.35,.55,.75,.95) for j in opponents)
        space=min(dist(q,projected(s,"theirs",j,2+travel)) for j in opponents)
        offside=" offside risk," if max(margin(s,shirt),projection(s,shirt,4))>0 else ""
        routes.append(f"#{shirt} {ROLES[s['ours_roles'][shirt]]} {odds[shirt]:.0%},{offside} {dx:+.0f} m upfield, "
                      f"lane clearance {lane:.1f} m and arrival space {space:.1f} m")
    first=next(iter(displayed_keys(text,LABELS)))
    start=text.index("Short pass projects to")
    return (text[:start]+"If a short kick reaches contact, native targeting estimates "+" / ".join(routes)+". "
            +text[text.index(first+"="):])
