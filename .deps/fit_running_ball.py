"""Fit and check the next shirt and time of first touch on distinct full-match seeds."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from math import dist

import numpy as np

from audit_running_balls import OUT, fixtures, flights
from match_store import load_match,save
from running_ball import UNCLAIMED,ball_at,encode,launch,predictions
from tactical_context import xy


def collect(path):
    game=load_match(path)
    rows=game["decisions"]
    xs=[];ms=[];ys=[];ts=[];ys_pos=[];nominal=[];vel=[];weights=[]
    for case in flights(game):
        label=case["receiver"]+(11 if "opponent" in case["result"] else 0) if case["result"]!="unclaimed" else UNCLAIMED
        opens=[]
        for t in range(case["tick"],min(case["end"],case["tick"]+6),2):
            match=launch(rows,t)
            if match is None or case["end"]>=len(rows):
                continue
            s=rows[t]["state"]
            x,mask=encode(s,t-match[0],match[1])
            if not mask[label]:
                continue
            opens.append((s,t,x,mask))
        for s,t,x,mask in opens:
            xs.append(x);ms.append(mask);ys.append(label);ts.append(case["end"]-t)
            ys_pos.append(np.array(case["arrival"])-np.array(xy(s["ball"]))*54.4)
            dest=ball_at(s,7)
            _,num=min((dist(xy(p),dest),ind+off) for team,off in (("ours",0),("theirs",11))
                      for ind,p in enumerate(s[team]) if mask[ind+off] and ind+off!=11+case["passer"])
            nominal.append(num);vel.append(np.asarray(xy(s["ball_direction"]))*54.4);weights.append(1/len(opens))
    return [np.asarray(q) for q in (xs,ms,ys,ts,ys_pos,nominal,vel,weights)]


def summary(data,params,threshold):
    x,mask,ys,ts,ds,nominal,velocity,w=data
    p,t=predictions(x,mask,params)
    arg=p.argmax(-1)
    arr=np.arange(len(x))
    eta=t[arr,arg]
    pos=velocity*((1-.978**eta)/.022)[:,None]
    naive=velocity*((1-.978**7)/.022)
    subsets=dict(all=np.ones(len(x),dtype=bool),predicted_runner=(arg>11)&(arg<22)&(p[arr,arg]>=threshold))
    out={}
    for k,m in subsets.items():
        contact=m&(ys!=UNCLAIMED)
        out[k]=dict(n=int(m.sum()),correct=float(np.average(arg[m]==ys[m],weights=w[m])),
                    nearest_correct=float(np.average(nominal[m]==ys[m],weights=w[m])),
                    eta_error_ticks=float(np.average(abs(eta[contact]-ts[contact]),weights=w[contact])),
                    arrival_error_m=float(np.average(np.linalg.norm(pos[contact]-ds[contact],axis=1),weights=w[contact])),
                    fixed_seven_tick_error_m=float(np.average(np.linalg.norm(naive[contact]-ds[contact],axis=1),weights=w[contact])))
    return out


def main():
    import torch
    from torch import nn
    base=OUT.parent
    train=[p for d in ("central-break/development/usual","central-break/confirmation/usual","shared-marking/development/original",
                       "shared-marking/confirmation/original","long-free-kick/confirmation/meet","contested-regain/development/original",
                       "defensive-offside-line/development/original") for p in sorted((base/d).glob("match-*.json"))]
    val=sorted((base/"long-free-kick/development/meet").glob("match-*.json"))
    test=fixtures()
    groups=dict(train=train,validation=val,test=test)
    seen=[p.name for paths in groups.values() for p in paths]
    assert len(set(seen))==len(seen)
    save(OUT/"split.json",{k:[int(p.stem.split("-")[-1]) for p in paths] for k,paths in groups.items()})
    data={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for group,paths in groups.items():
            arrays=[d for d in pool.map(collect,paths) if len(d[0])]
            data[group]=[np.concatenate(q) for q in zip(*arrays)]
            print(group,len(paths),len(data[group][0]),flush=True)
    torch.manual_seed(39331)
    torch.set_num_threads(3)
    xt,mt,*_=data["train"]
    mean=xt[mt].mean(0);scale=np.maximum(.05,xt[mt].std(0))
    def batch(d):
        x,m,y,t,*_=d
        return tuple(torch.from_numpy(a) for a in (np.clip((x-mean)/scale,-8,8),m,y,
                     np.minimum(30,t).astype(np.float32)/10,d[-1].astype(np.float32)))
    x,m,y,t,w=batch(data["train"])
    val=batch(data["validation"])
    net=nn.Sequential(nn.Linear(x.shape[-1],48),nn.ReLU(),nn.Linear(48,32),nn.ReLU(),nn.Linear(32,2))
    opt=torch.optim.AdamW(net.parameters(),lr=.0018)
    def loss(x,m,y,t,w):
        z=net(x)
        ids=torch.arange(len(x))
        ce=nn.functional.cross_entropy(z[...,0].masked_fill(~m,-1e5),y,reduction="none")
        err=nn.functional.smooth_l1_loss(z[ids,y,1],t,reduction="none")
        return ((ce+err*(y!=UNCLAIMED))*w).sum()/w.sum()
    best=float("inf")
    target=OUT/"first-touch.npz"
    for epoch in range(32):
        for idx in torch.randperm(len(x)).split(128):
            value=loss(x[idx],m[idx],y[idx],t[idx],w[idx])
            opt.zero_grad();value.backward();opt.step()
        with torch.no_grad():
            score=float(loss(*val))
            if score<best:
                best=score
                params=dict(mean=mean,scale=scale)
                for j,layer in enumerate(net[::2]):
                    params[f"w{j}"]=layer.weight.numpy().T.copy()
                    params[f"b{j}"]=layer.bias.numpy().copy()
                z=net(val[0][:30]);p,d=predictions(data["validation"][0][:30],data["validation"][1][:30],params)
                assert np.allclose(p,z[...,0].masked_fill(~val[1][:30],-1.e5).softmax(-1),atol=.0001)
                assert np.allclose(d,(z[...,1]*10).clamp(1,30),atol=.0001)
                np.savez_compressed(target,**params)
    with np.load(target) as params:
        stats={k:summary(data[k],params,.60) for k in ("validation","test")}
    save(OUT/"forecast.json",dict(path=str(target.relative_to(base.parents[2])),sha256=sha256(target.read_bytes()).hexdigest(),
                                 confidence=.60,metrics=stats))
    print(stats,flush=True)


if __name__=="__main__":
    main()
