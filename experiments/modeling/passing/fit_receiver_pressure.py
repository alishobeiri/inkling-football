"""Estimate whether the receiver can keep the ball long enough to make a play."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import numpy as np

from audit_receiver_pressure import OUT,outcome
from branch_box_approach import ROOT,groups
from fit_pass_counter_risk import archive,zone
from match_store import load_match,save
from pass_counter_risk import POWER,ready
from receiver_pressure import features


def sample(p):
    g=load_match(p)
    rows=g["decisions"]+[dict(state=g["final_state"])]
    records=[]
    for i,r in enumerate(rows[:-150]):
        if r["reply"] not in POWER or not ready(rows,i):
            continue
        kind,danger,_=outcome(rows,i)
        if kind in ("restart after receipt","unresolved"):
            continue
        reached=kind in ("kept after receipt","lost after receiver input","lost on receiver's first touch")
        trapped=kind=="lost on receiver's first touch"
        x,_=features(rows,i,r["reply"])
        records.append((x,(reached,trapped,danger)))
    return records


def main():
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(3)
    torch.manual_seed(221711)
    OUT.mkdir(exist_ok=True)
    base=archive()
    sets=dict(train=[p for i,p in enumerate(base) if i%6],tune=base[::6],test=groups()["test"])
    assert len({p.name for paths in sets.values() for p in paths})==sum(map(len,sets.values()))
    save(OUT/"forecast-design.json",dict(sets={k:[p.name for p in paths] for k,paths in sets.items()},method=
         "Predict whether a pass reaches any teammate, then whether the receiving player loses it within one "
         "second before any kick or shot input. Include direction of pressure, available next passes and "
         "projected receiver separation. Keep attacking and restart context separate. Report trap accuracy "
         "on completed passes in sixty separate matches. Require better probability error than the zone by "
         "pass-type estimator and at least 1.5x prevalence in the highest fifth defined on the tuning set."))
    data={}
    for split,paths in sets.items():
        with ProcessPoolExecutor(max_workers=4) as pool:
            result=[r for part in pool.map(sample,paths) for r in part]
        data[split]=tuple(np.asarray(v,dtype=np.float32) for v in zip(*result))
        print(split,len(paths),len(result),data[split][1].sum(0),flush=True)
    x,y=data["train"]
    mean=x.mean(0)
    scale=x.std(0).clip(.07)
    def batch(split):
        a,b=data[split]
        return torch.from_numpy(((a-mean)/scale).clip(-6,6)),torch.from_numpy(b)
    xt,yt=batch("train")
    xv,yv=batch("tune")
    model=nn.Sequential(nn.Linear(x.shape[-1],64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,2))
    opt=torch.optim.AdamW(model.parameters(),lr=.0012)
    def loss(a,b):
        hits=b[:,0]>0
        return F.binary_cross_entropy_with_logits(a[:,0],b[:,0])+F.binary_cross_entropy_with_logits(a[hits,1],b[hits,1])
    best=float("inf")
    path=OUT/"pressure.npz"
    for epoch in range(23):
        for ids in torch.randperm(len(xt)).split(320):
            if not (yt[ids,0]>0).any():
                continue
            opt.zero_grad()
            loss(model(xt[ids]),yt[ids]).backward()
            opt.step()
        with torch.no_grad():
            error=float(loss(model(xv),yv))
            if error<best:
                best=error
                params=dict(mean=mean,scale=scale)
                for j,layer in enumerate(model[::2]):
                    params[f"w{j}"]=layer.weight.numpy().T.copy()
                    params[f"b{j}"]=layer.bias.numpy().copy()
                np.savez_compressed(path,**params)
    from receiver_pressure import predict
    with np.load(path) as params:
        pu=predict(data["tune"][0],params)
        ps=predict(data["test"][0],params)
    limit=float(np.quantile(pu[data["tune"][1][:,0]>0,1],.8))
    a,b=data["test"]
    rec=b[:,0]>0
    high=rec & (ps[:,1]>=limit)
    hit=y[:,0]>0
    z=zone(x)
    prior=y[hit,1].mean()
    table=np.asarray([(y[hit&(z==k),1].sum()+12*prior)/((hit&(z==k)).sum()+12) for k in range(36)])
    stats=dict(attempts=len(b),received=int(rec.sum()),trapped=int(b[rec,1].sum()),
               alerted_receptions=int(high.sum()),alerted_traps=int(b[high,1].sum()),
               rate=float(b[rec,1].mean()),high_rate=float(b[high,1].mean()),
               brier=float(((ps[rec,1]-b[rec,1])**2).mean()),zone_brier=float(((table[zone(a[rec])]-b[rec,1])**2).mean()))
    usable=stats["alerted_traps"]>=15 and stats["high_rate"]>=1.5*stats["rate"] and stats["brier"]<stats["zone_brier"]
    cfg=dict(path=str(path.relative_to(ROOT)),sha256=sha256(path.read_bytes()).hexdigest(),threshold=limit)
    save(OUT/"calibration.json",dict(config=cfg,usable=usable,holdout=stats))
    print("reserved first-touch risk",usable,stats,flush=True)


if __name__=="__main__":
    main()
