"""Fit a next-touch forecast on historical flight starts and check it on entirely separate seeds."""
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
import json,sys
import numpy as np
from audit_final_receptions import OUT,ROOT
from match_store import load_match,save
from pass_defender_assignment import released
from running_ball import encode,UNCLAIMED,predictions,ball_at
from tactical_context import xy
from math import dist

def gather(path):
    g=load_match(path);rows=g["decisions"];data=[]
    for i in range(1,len(rows)-46):
        k=released(rows,i)
        if k is None:continue
        s=rows[i]["state"];x,mask=encode(s,0,k);label=UNCLAIMED
        for age in range(1,46):
            z=rows[i+age]["state"];side,num=z["possession"]
            if z["score"]!=s["score"] or z["mode"]!="normal":break
            if side!=-1:label=side*11+num;break
        if not mask[label]:continue
        data.append((x,mask,label,age,k,np.asarray(xy(z["ball"])),np.asarray(xy(s["ball"])),np.asarray(xy(s["ball_direction"]))))
    return data

def run():
    import torch
    from torch import nn
    byseed={}
    for p in sorted((ROOT/"runs/hard-development").glob("**/usual/match-*.json")):
        s=int(p.stem.split("-")[-1]);l=p.parents[1].name
        if l in ("medium","hard") and 15100<=s<16000:byseed.setdefault(s,{}).setdefault(l,p)
    rng=np.random.default_rng(4401);seeds=sorted(byseed);rng.shuffle(seeds)
    splits={name:[p for s in ss for p in byseed[s].values()] for name,ss in (("train",seeds[:145]),("tune",seeds[145:180]),("test",seeds[180:225]))}
    save(OUT/"forecast-design.json",dict(groups={k:[str(p.relative_to(ROOT)) for p in ps] for k,ps in splits.items()},
         method="At the first loose tick of an open-play opposition kick, predict the next player to control it (or no control) and time to control. Include shots, intercepted passes, aerial balls and cross-field deliveries. Pick weights on tune only. On separate test games require at least 100 predicted opponent receivers at >0.60 confidence, 70% correct shirts and mean arrival error under 5m."))
    groups={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for key,paths in splits.items():
            rows=[r for g in pool.map(gather,paths) for r in g]
            groups[key]=tuple(np.asarray(c) for c in zip(*rows));print(key,len(paths),len(rows),flush=True)
    xt,mt,*_=groups["train"];mu=xt[mt].mean(0);std=xt[mt].std(0).clip(.05)
    def inputs(v):return tuple(torch.from_numpy(a) for a in (np.clip((v[0]-mu)/std,-8,8),v[1],v[2],v[3].clip(1,30).astype(np.float32)/10))
    torch.manual_seed(4401);torch.set_num_threads(3)
    tr=inputs(groups["train"]);val=inputs(groups["tune"])
    net=nn.Sequential(nn.Linear(xt.shape[-1],48),nn.ReLU(),nn.Linear(48,32),nn.ReLU(),nn.Linear(32,2))
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    def loss(b):
        x,m,y,eta=b;z=net(x);idx=torch.arange(len(x));owned=y!=UNCLAIMED
        return nn.functional.cross_entropy(z[...,0].masked_fill(~m,-1e5),y)+nn.functional.smooth_l1_loss(z[idx[owned],y[owned],1],eta[owned])
    best=100;model_path=OUT/"next-touch.npz"
    for epoch in range(24):
        for ix in torch.randperm(len(tr[0])).split(160):
            opt.zero_grad();cost=loss([a[ix] for a in tr]);cost.backward();opt.step()
        with torch.no_grad():
            objective=float(loss(val))
            if objective<best:
                best=objective;params=dict(mean=mu,scale=std)
                for j,layer in enumerate(net[::2]):
                    params[f"w{j}"]=layer.weight.numpy().T.copy();params[f"b{j}"]=layer.bias.numpy().copy()
                np.savez_compressed(model_path,**params)
    with np.load(model_path) as model:
        stats={}
        for key in ("tune","test"):
            x,m,y,t,kicker,end,ball,v=groups[key];p,eta=predictions(x,m,model);n=p.argmax(1);idx=np.arange(len(p))
            chosen=(n>11)&(n<22)&(n!=11+kicker)&(p[idx,n]>=.60)&(eta[idx,n]>=4)
            xy_hat=ball+((1-.978**eta[idx,n])/.022)[:,None]*v
            sel=chosen&(y<22)
            stats[key]=dict(kicks=len(y),warnings=int(chosen.sum()),correct=float((n[chosen]==y[chosen]).mean()),
                 arrival_error_m=float((np.linalg.norm(xy_hat[sel]-end[sel],axis=1)*54.4).mean()),
                 eta_error=float(abs(eta[idx,n][sel]-t[sel]).mean()))
    v=stats["test"];passed=v["warnings"]>=100 and v["correct"]>=.7 and v["arrival_error_m"]<5
    save(OUT/"forecast.json",dict(path=str(model_path.relative_to(ROOT)),sha256=sha256(model_path.read_bytes()).hexdigest(),confidence=.60,metrics=stats,passed=passed))
    print(passed,stats,flush=True)
if __name__=="__main__":run()
