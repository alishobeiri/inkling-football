"""Learn impending wing passes from completed matches, with splits by simulator seed."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audit_inside_receptions import scan
from inward_pass_forecast import inputs
from match_store import load_match,save
from opponent_receiver import NO_PASS,probabilities,weights

RUN=ROOT/"runs/tinker-imitation";OUT=RUN/"concession-risk/inside-runner/forecast"
OLD=json.loads((RUN/"opponent-pass-forecast/model.json").read_text())


def design():
    file=OUT/"design.json"
    if file.exists():return json.loads(file.read_text())
    groups=defaultdict(list)
    for f in sorted(RUN.rglob("settings.json")):
        m=json.loads(f.read_text())
        if m.get("scenario")!="11_vs_11_stochastic" or m.get("interval")!=1 or "demonstration_scout" not in m.get("features",{}):continue
        for p in sorted(f.parent.glob("match-*.json")):
            seed=int(p.stem.split("-")[-1])
            if 0<seed<7300:groups[seed].append(str(p.relative_to(ROOT)))
    qualification={s for f in (ROOT/"runs/staged-reliability").glob("*/*/frozen.json") for s in json.loads(f.read_text())["seeds"]}
    rng=random.Random(83701);seeds=sorted(set(groups)-qualification);rng.shuffle(seeds)
    # Cap highly repeated seeds. Dedupe exact positions across their policies.
    paths={s:rng.sample(groups[s],min(3,len(groups[s]))) for s in seeds}
    n=len(seeds)
    spec=dict(train=seeds[:int(.65*n)],tune=seeds[int(.65*n):int(.82*n)],test=seeds[int(.82*n):],paths=paths,
              target="A distinct opponent receives inside after a wide release in the next 0 to 1.2 seconds. Only current and earlier observations enter the prediction. An alert names the receiver. Select the cutoff on tuning seeds and require more correct alerts at equal or better precision than the old forecast on reserved seeds.")
    save(file,spec);return json.loads(file.read_text())


def collect(job):
    seed,paths=job;out=OUT/f"seed-{seed}.npz"
    if out.exists():return
    xs=[];masks=[];ys=[];seen=set()
    for path in paths:
        g=load_match(ROOT/path);rows=g["decisions"];assert g["finished"] and len(rows)==g["frames"]==3001
        _,passes=scan(g,seed);labels={}
        for p in passes:
            r=p["release"];owner=p["passer"]
            for j in range(r,max(-1,r-13),-1):
                s=rows[j]["state"]
                if s["mode"]!="normal" or s["possession"]!=[1,owner]:break
                labels[j]=p["receiver"]
        for i in range(0,len(rows)-34,3):
            s=rows[i]["state"];side,n=s["possession"];bx,by,_=s["ball"]
            if side!=1 or not n or s["mode"]!="normal" or not -.995<bx<-.12 or abs(by)*83.6<15:continue
            x,mask=inputs(rows,i);y=labels.get(i,NO_PASS)
            ident=(i,x.tobytes(),mask.tobytes(),y)
            if ident in seen:continue
            seen.add(ident);xs.append(x);masks.append(mask);ys.append(y)
    if not xs:raise ValueError(f"No wing touches on seed {seed}")
    tmp=out.with_suffix(".partial.npz")
    np.savez_compressed(tmp,x=np.asarray(xs,dtype=np.float32),mask=np.asarray(masks),y=ys);tmp.replace(out)


def load(seeds):
    chunks=[]
    for seed in seeds:
        with np.load(OUT/f"seed-{seed}.npz") as a:chunks.append([a[k] for k in ("x","mask","y")])
    return [np.concatenate(c) for c in zip(*chunks)]


def stats(p,y,cut):
    rid=p[:,:NO_PASS].argmax(1);alerts=p[np.arange(len(p)),rid]>=cut
    good=alerts & (rid==y);n=int(alerts.sum());k=int(good.sum())
    return dict(positions=len(y),passes=int((y!=NO_PASS).sum()),alerts=n,correct=k,
                precision=k/max(1,n),recall=k/max(1,int((y!=NO_PASS).sum())))


def fit(d):
    import torch
    from torch import nn
    torch.set_num_threads(3);torch.manual_seed(9043)
    train,tune,test=[load(d[k]) for k in ("train","tune","test")]
    x,m,y=train;mean=x[m].mean(0);scale=np.maximum(.05,x[m].std(0))
    def tensors(a):
        x,m,y=a
        return torch.from_numpy(np.clip((x-mean)/scale,-8,8)),torch.from_numpy(m),torch.from_numpy(y).long()
    xt,mt,yt=tensors(train);xv,mv,yv=tensors(tune)
    net=nn.Sequential(nn.Linear(len(mean),64),nn.ReLU(),nn.Linear(64,40),nn.ReLU(),nn.Linear(40,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.0012);best=float("inf")
    target=OUT/"inward.npz"
    for epoch in range(23):
        for ix in torch.randperm(len(yt)).split(256):
            logits=net(xt[ix])[...,0].masked_fill(~mt[ix],-1e5)
            loss=nn.functional.cross_entropy(logits,yt[ix]);opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            val=net(xv)[...,0].masked_fill(~mv,-1e5)
            nll=nn.functional.cross_entropy(val,yv).item()
            if nll<best:
                best=nll;params=dict(mean=mean,scale=scale)
                for k,layer in enumerate(net[::2]):
                    params[f"w{k}"]=layer.weight.detach().numpy().T.copy();params[f"b{k}"]=layer.bias.detach().numpy().copy()
                assert np.allclose(probabilities(tune[0][:32],tune[1][:32],params),val[:32].softmax(-1).numpy(),atol=.0001)
                np.savez_compressed(target,**params)
    model=dict(path=str(target.relative_to(ROOT)),sha256=sha256(target.read_bytes()).hexdigest())
    def predictions(a,old=False):
        x,m,y=a;cfg=OLD if old else model;w=weights(cfg["path"],cfg["sha256"])
        return np.concatenate([probabilities(x[i:i+256,:,:len(w["mean"])],m[i:i+256],w) for i in range(0,len(y),256)])
    old=stats(predictions(tune,True),tune[2],.28);p=predictions(tune)
    choices=[(float(c),stats(p,tune[2],c)) for c in np.arange(.06,.81,.01)]
    valid=[item for item in choices if item[1]["precision"]>=max(.20,old["precision"])]
    cut,tuned=max(valid or choices,key=lambda it:(it[1]["correct"] if valid else it[1]["precision"],it[1]["precision"]))
    baseline=stats(predictions(test,True),test[2],.28);actual=stats(predictions(test),test[2],cut)
    passed=actual["precision"]>=baseline["precision"] and actual["correct"]>baseline["correct"]
    save(OUT/"model.json",dict(**model,cutoff=cut))
    save(OUT/"held-out.json",dict(training_positions=len(yt),tuning=dict(usual=old,imminent=tuned),
         test=dict(usual=baseline,imminent=actual),cutoff=cut,advance=passed))
    print((OUT/"held-out.json").read_text(),flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True);d=design()
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(collect,[(s,paths) for s,paths in d["paths"].items()]))
    fit(d)
