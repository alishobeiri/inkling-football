"""Predict when an explicit switch will deliver a better defender than the game's automatic selection."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from audit_final_receptions import OUT
from loose_ball_switch import predict
from match_store import save
DEST=OUT/"native-switch"
def load(paths):
    arrays=[]
    for path in paths:
        p=Path(path);seed=p.stem.replace("match-","seed-")
        with np.load(DEST/p.parents[1].name/(seed+".npz")) as f:arrays.append(tuple(f[k] for k in ("x","m","y","desired")))
    return tuple(np.concatenate(v) for v in zip(*arrays))
def stats(data,param,cut,auto):
    x,m,y,shirt=data;p=predict(x,m,param);n=np.flatnonzero(shirt>=0);target=shirt[n]
    valid=(p[n,target,0]>=cut)&(p[n,target,1]<=auto)
    worth=(y[n,0]==target)&(y[n,1]!=target)
    return dict(all=len(x),qualified=len(n),total_useful=int(worth.sum()),called=int(valid.sum()),successful=int((worth&valid).sum()),
        precision=float(worth[valid].mean()) if valid.any() else 0,base_precision=float(worth.mean()),
        tap_accuracy=float(np.mean(p[...,0].argmax(1)==y[:,0])),usual_accuracy=float(np.mean(p[...,1].argmax(1)==y[:,1])))
def run():
    import torch
    from torch import nn
    design=json.loads((OUT/"forecast-design.json").read_text())["groups"];groups={k:load(v) for k,v in design.items()}
    xt,mt,_,_=groups["train"];mu=xt[mt].mean(0);scale=xt[mt].std(0).clip(.05)
    def prepared(v):
        x,m,y,_=v
        return tuple(torch.as_tensor(a) for a in (np.clip((x-mu)/scale,-8,8),m,y))
    torch.manual_seed(66211);torch.set_num_threads(2)
    train,tune=prepared(groups["train"]),prepared(groups["tune"])
    net=nn.Sequential(nn.Linear(xt.shape[-1],48),nn.ReLU(),nn.Linear(48,32),nn.ReLU(),nn.Linear(32,2))
    opt=torch.optim.AdamW(net.parameters(),lr=.002);best=float("inf");path=DEST/"switch.npz"
    def loss(v):
        x,m,y=v;z=net(x).masked_fill(~m[...,None],-1e5)
        return sum(nn.functional.cross_entropy(z[...,h],y[:,h]) for h in (0,1))
    for epoch in range(30):
        for idx in torch.randperm(len(train[0])).split(128):
            opt.zero_grad();v=loss([a[idx] for a in train]);v.backward();opt.step()
        with torch.no_grad():
            val=float(loss(tune))
            if val<best:
                best=val;params=dict(mean=mu,scale=scale)
                for j,l in enumerate(net[::2]):
                    params[f"w{j}"]=l.weight.numpy().T.copy();params[f"b{j}"]=l.bias.numpy().copy()
                np.savez_compressed(path,**params)
    with np.load(path) as params:
        grid=[]
        for cut in (.55,.65,.75,.85,.90):
            for auto in (.10,.25,.40,.55):
                v=stats(groups["tune"],params,cut,auto)
                if v["called"]>=12 and v["precision"]>=max(.78,v["base_precision"]+.15):
                    grid.append((v["called"],v["precision"],cut,auto))
        if not grid:
            save(DEST/"model-check.json",dict(passed=False,reason="no tuning threshold reached the native selection precision target"));print("No threshold");return
        _,_,cut,auto=max(grid);t=stats(groups["tune"],params,cut,auto);v=stats(groups["test"],params,cut,auto)
    passed=v["called"]>=15 and v["precision"]>=max(.75,v["base_precision"]+.10)
    save(DEST/"model-check.json",dict(passed=passed,cut=cut,auto=auto,path=str(path.relative_to(OUT.parents[2])),sha256=sha256(path.read_bytes()).hexdigest(),tuning=t,test=v))
    print(passed,cut,auto,t,v,flush=True)
if __name__=="__main__":run()
