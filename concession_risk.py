"""Estimate an actionable upcoming goal threat from the current ball, back line and goalkeeper."""
from math import hypot
import numpy as np
from tactical_context import xy


def features(s):
    bx,by=xy(s["ball"])
    side,owner=s["possession"]
    if s["mode"]!="normal" or side==0 or not -.90<bx<.22:
        return None
    n=s["active"]
    mx,my=xy(s["ours"][n]);gx,gy=xy(s["ours"][0])
    vx,vy=xy(s["ball_direction"])
    sign=-1 if by<0 else 1
    dx,dy=xy(s["theirs_direction"][owner]) if side==1 else (0,0)
    out=[bx,by*sign,hypot(1+bx,by),s["ball"][2],vx,vy*sign,s["ball_direction"][2],side==1,
         mx-bx,(my-by)*sign,hypot(mx-bx,my-by),n==0,1+gx,gy*sign,hypot(gx-bx,gy-by),dx,dy*sign]
    field=[xy(p) for i,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if i and on]
    rivals=[xy(p) for i,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])) if i and on]
    for team in (field,rivals):
        distances=sorted(hypot(x-bx,y-by) for x,y in team)
        behind=[(x,y) for x,y in team if x<=bx]
        # Project the central shooting line between the ball and the centre of goal.
        covers=sorted(abs(y-(1+x)*by/(1+bx)) for x,y in behind)
        out.extend([*(distances+[2,2,2])[:3],len(behind),*(covers+[2,2])[:2],
                    sum(x<-.65 and abs(y)<.24 for x,y in team)])
    for ahead in (3,8):
        px,py=bx+ahead*vx,by+ahead*vy
        near=[]
        for team in ("ours","theirs"):
            dst=[]
            for i,(p,v,on) in enumerate(zip(s[team],s[team+"_direction"],s[team+"_active"])):
                if not on or i==0:
                    continue
                x,y=xy(p);ux,uy=xy(v)
                dst.append(hypot(x+ahead*ux-px,y+ahead*uy-py))
            near.append(min(dst,default=2))
        out.extend([*near,near[0]-near[1]])
    return np.asarray(out,dtype=np.float32)


def predict(x,m):
    # Evaluate the shallow trees together for a single pitch or a batch of pitches.
    single=x.ndim==1
    x=np.atleast_2d(x)
    trees=np.arange(len(m["value"]))[None,:]
    rows=np.arange(len(x))[:,None]
    node=np.zeros((len(x),trees.shape[1]),dtype=int)
    for _ in range(int(m["depth"])):
        f=m["feature"][trees,node]
        go_left=x[rows,f]<=m["threshold"][trees,node]
        node=np.where(go_left,m["left"][trees,node],m["right"][trees,node])
    z=m["bias"]+m["rate"]*m["value"][trees,node].sum(axis=1)
    p=1/(1+np.exp(-np.clip(z,-30,30)))
    return float(p[0]) if single else p


def messages(game,index):
    from demonstration_scout import messages as usual,weights
    cfg=game["features"]["concession_risk"]
    x=features(game["decisions"][index]["state"])
    if x is None or predict(x,weights(cfg["path"],cfg["sha256"]))<cfg["threshold"]:
        return usual(game,index)
    if cfg["mode"]=="field":
        from choice_context import messages as field
        return field(dict(game,system_prompt=cfg["geometry_system"]),index)
    from spatial_scout import messages as spatial
    fs=dict(game["features"],spatial_scout=dict(**cfg["spatial"],scope="all",weight=1.))
    return spatial(dict(game,features=fs),index)
