"""Predict 10-second scoring and concession outcomes from live geometry and a proposed defensive heading."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import blake2b, sha256
import json
from math import cos, dist, hypot, pi, sin
from pathlib import Path

import numpy as np
import orjson
from extract_action_values import ROOT,scenario
from tactical_context import KEYS
from test_turnover_value_pairs import OUT
from turnover_heading import after_loss

DEST=OUT/"geometry-value-model"


def facts(s,key):
    def metres(p):
        return p[0]*54.4,p[1]*83.6
    side,owner=s["possession"]
    active=s["active"]
    bx,by=metres(s["ball"])
    mx,my=metres(s["ours"][active])
    vx,vy=metres(s["ours_direction"][active])
    ux,uy=metres(s["ball_direction"])
    if side==1:
        ux,uy=metres(s["theirs_direction"][owner])
    dirs=s["theirs_direction"]
    rival=min((j for j,on in enumerate(s["theirs_active"]) if on),
              key=lambda j:dist((mx,my),metres(s["theirs"][j])))
    rx,ry=metres(s["theirs"][rival])
    rvx,rvy=metres(dirs[rival])
    ours=[metres(p) for j,(on,p) in enumerate(zip(s["ours_active"],s["ours"])) if on and j not in (0,active)]
    others=[metres(p) for on,p in zip(s["theirs_active"],s["theirs"]) if on]
    second=min((dist((bx,by),p) for p in ours),default=60)
    behind=sum(x<bx for x,y in ours)
    gaps=sorted(dist((bx,by),p) for p in others)
    flip=-1 if by<0 else 1
    dx=cos(KEYS.index(key)*pi/4);dy=sin(KEYS.index(key)*pi/4)
    geom=[bx,abs(by),mx-bx,(my-by)*flip,vx,vy*flip,ux,uy*flip,rx-bx,(ry-by)*flip,
          rvx,rvy*flip,float(side==1),float("sprint" in s["sticky"]),s["ball"][2],
          second,behind,gaps[0],gaps[min(1,len(gaps)-1)]]
    # The button's projections toward ball, goal, and active opponent are comparable on both wings.
    comparisons=[(bx-mx,by-my),(bx+3*ux-mx-2*vx,by+3*uy-my-2*vy),
                 (rx+3*rvx-mx-2*vx,ry+3*rvy-my-2*vy),(-54.4-mx,-my),(vx,vy)]
    heading=[dx,dy*flip]
    for x,y in comparisons:
        norm=max(.1,hypot(x,y))
        heading.extend([(x*dx+y*dy)/norm,flip*(x*dy-y*dx)/norm])
    return geom+heading


def gather(item):
    seed,paths=item
    for path in paths:
        g=orjson.loads(path.read_bytes())
        rs=g.get("decisions",[])
        if (not g.get("finished") or g.get("view")!=12 or len(rs)!=3001 or g["frames"]!=3001 or
            "ours_direction" not in rs[0]["state"] or "theirs_direction" not in rs[0]["state"]):
            continue
        x=[];y=[]
        for i,row in enumerate(rs[:-100]):
            key=row["reply"]
            if key not in KEYS or after_loss(rs,i) is None:
                continue
            s=row["state"]
            x.append(facts(s,key))
            end=rs[i+100]["state"]["score"]
            y.append([int(end[k]>s["score"][k]) for k in (0,1)])
        return seed,x,y
    return seed,[],[]


def fold(seed):
    return int.from_bytes(blake2b(str(seed).encode(),digest_size=4).digest(),"big")%5


def extract():
    design=json.loads((OUT/"design.json").read_text())
    reserved={int(Path(p).stem[6:]) for paths in design["groups"].values() for p in paths}
    inv=defaultdict(list)
    for path in sorted((ROOT/"runs").rglob("match-*.json")):
        if (path.stem[6:].isdigit() and int(path.stem[6:]) not in reserved and
            not 14955<=int(path.stem[6:])<=15099 and scenario(path.parent)=="11_vs_11_stochastic"):
            inv[int(path.stem[6:])].append(path)
    xs=[];ys=[];seeds=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for seed,x,y in pool.map(gather,sorted(inv.items()),chunksize=8):
            if x:
                xs.extend(x);ys.extend(y);seeds.extend([seed]*len(y))
    np.savez_compressed(DEST/"examples.npz",x=np.asarray(xs,dtype='f4'),y=np.asarray(ys,dtype='f4'),seed=seeds)
    print("Geometry samples",len(xs),"distinct medium seeds",len(set(seeds)),"positive outcomes",np.sum(ys,axis=0),flush=True)


def fit():
    import torch
    from torch import nn
    torch.manual_seed(15015);torch.set_num_threads(2)
    with np.load(DEST/"examples.npz") as z:
        x,y,seeds=z["x"],z["y"],z["seed"]
    hold=np.isin(seeds,[s for s in set(seeds) if fold(s)==0])
    mean=x[~hold].mean(0);scale=x[~hold].std(0).clip(.1)
    X=torch.from_numpy(((x-mean)/scale).clip(-5,5))
    Y=torch.from_numpy(y)
    m=nn.Sequential(nn.Linear(X.shape[1],48),nn.Tanh(),nn.Linear(48,2))
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.02)
    best=None;best_loss=float('inf')
    idx=torch.from_numpy(np.flatnonzero(~hold));val=torch.from_numpy(np.flatnonzero(hold))
    for epoch in range(12):
        for batch in idx[torch.randperm(len(idx))].split(256):
            opt.zero_grad()
            loss=nn.functional.binary_cross_entropy_with_logits(m(X[batch]),Y[batch])
            loss.backward();opt.step()
        with torch.no_grad():
            loss=nn.functional.binary_cross_entropy_with_logits(m(X[val]),Y[val]).item()
            if loss<best_loss:
                best_loss=loss;best=(epoch,{k:v.detach().numpy().copy() for k,v in m.state_dict().items()})
    epoch,params=best
    model=dict(mean=mean,scale=scale,w0=params["0.weight"].T,b0=params["0.bias"],
               w1=params["2.weight"].T,b1=params["2.bias"])
    np.savez_compressed(DEST/"action-values.npz",**model)
    base=y[~hold].mean(axis=0)
    p=predict(model,x[hold])
    report=dict(train_seeds=len(set(seeds[~hold])),validation_seeds=len(set(seeds[hold])),train=len(idx),validation=len(val),
        validation_scored=int(y[hold,0].sum()),validation_conceded=int(y[hold,1].sum()),chosen_epoch=epoch+1,
        prevalence_brier=np.mean((y[hold]-base)**2,axis=0).tolist(),model_brier=np.mean((y[hold]-p)**2,axis=0).tolist(),
        weights_digest=sha256((DEST/"action-values.npz").read_bytes()).hexdigest())
    (DEST/"validation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


def predict(model,x):
    z=np.clip((x-model["mean"])/model["scale"],-5,5)
    out=np.tanh(z@model["w0"]+model["b0"])@model["w1"]+model["b1"]
    return 1/(1+np.exp(-np.clip(out,-30,30)))


if __name__=="__main__":
    DEST.mkdir(exist_ok=True)
    if not (DEST/"examples.npz").exists():
        extract()
    fit()
