"""Learn pass loss, the resulting counterattack, and the attacking return from actual plays."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from audit_running_balls import fixtures
from branch_box_approach import OUT as BOX,ROOT
from fit_shooting_lane import archive
from match_store import load_match,save
from pass_counter_risk import pass_facts,predictions,ready

OUT=BOX.parent/"pass-counter-risk"


def consequence(rows,i):
    s=rows[i]["state"]
    first=None
    goal=0
    box=False
    for j in range(i+1,min(len(rows),i+141)):
        z=rows[j]["state"]
        if z["score"]!=s["score"]:
            goal=1 if z["score"][0]>s["score"][0] else -1
            if first is None and goal<0:
                first=(1,j)
            break
        if z["mode"]!="normal":
            break
        side,shirt=z["possession"]
        if first is None:
            if j-i>40:
                break
            if side==1 or side==0 and shirt!=s["active"]:
                first=(side,j)
        if first:
            if side==1-first[0] or j-first[1]>100:
                break
            if side==first[0]:
                x,y=z["ball"][:2]
                box|=(x if side==0 else -x)*54.4>=37.9 and abs(y)*83.6<=20.16
    lost=bool(first and first[0]==1)
    kept=bool(first and first[0]==0)
    return lost,lost and (box or goal==-1),kept and (box or goal==1),goal==-1,goal==1,kept


def sample(p):
    g=load_match(p)
    rows=g["decisions"]+[dict(state=g["final_state"])]
    data=[]
    for i,r in enumerate(rows[:-140]):
        k=r["reply"]
        if k not in ("p","l","h") or not ready(rows,i):
            continue
        x,_=pass_facts(rows,i,k)
        data.append((x,consequence(rows,i)))
    return data


def zone(x):
    return (np.argmax(x[:,:3],axis=1)*12+np.digitize(x[:,3],[-27.,0.,27.])*3
            +np.digitize(x[:,4],[11.,22.]))


def main():
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(3)
    torch.manual_seed(182773)
    OUT.mkdir(exist_ok=True)
    base=archive()
    sets=dict(train=[p for k,p in enumerate(base) if k%6], tune=base[::6],test=fixtures())
    assert len({p.name for v in sets.values() for p in v})==sum(map(len,sets.values()))
    save(OUT/"design.json",dict(sets={k:[p.name for p in v] for k,v in sets.items()},method=
         "Open-play pass requests by the active outfielder with a heading and no other kick queued in the "
         "last 1.2 s of this possession. Observe the next different owner for 4 s. If an opponent is first, "
         "count a dangerous loss when that attack takes possession in our penalty area or scores before "
         "we regain or play stops, within 10 s. For a teammate first, credit the equivalent positive attack. "
         "Predict both outcomes from visible positions, motion, pass type, goalkeeper, nearby cover and runners. "
         "Freeze a high-risk threshold on tuning games and require at least 2x the ordinary dangerous-loss rate, "
         "more than 40 examples and better Brier scores for dangerous losses than both simple base rate and "
         "field-zone by pass-type. Check scoring outcomes in identical-state and full games separately."))
    samples={}
    for group,paths in sets.items():
        with ProcessPoolExecutor(max_workers=4) as pool:
            rows=[r for part in pool.map(sample,paths) for r in part]
        samples[group]=tuple(np.asarray(col,dtype=np.float32) for col in zip(*rows))
        print(group,len(paths),len(rows),samples[group][1].sum(0).astype(int).tolist(),flush=True)
    x,y=samples["train"]
    mean=x.mean(0)
    scale=x.std(0).clip(.07)
    def batch(key):
        a,b=samples[key]
        return torch.from_numpy(((a-mean)/scale).clip(-6,6)),torch.from_numpy(b)
    xt,yt=batch("train")
    xv,yv=batch("tune")
    net=nn.Sequential(nn.Linear(x.shape[-1],64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,3))
    opt=torch.optim.AdamW(net.parameters(),lr=.0014)
    def loss(z,b):
        lost=b[:,0]>0
        return (F.binary_cross_entropy_with_logits(z[:,0],b[:,0])
                +F.binary_cross_entropy_with_logits(z[lost,1],b[lost,1])
                +F.binary_cross_entropy_with_logits(z[:,2],b[:,2]))
    best=float("inf")
    path=OUT/"counter-risk.npz"
    for epoch in range(24):
        for indices in torch.randperm(len(xt)).split(256):
            if not (yt[indices,0]>0).any():
                continue
            opt.zero_grad()
            loss(net(xt[indices]),yt[indices]).backward()
            opt.step()
        with torch.no_grad():
            val=float(loss(net(xv),yv))
            if val<best:
                best=val
                params=dict(mean=mean,scale=scale)
                for j,layer in enumerate(net[::2]):
                    params[f"w{j}"]=layer.weight.numpy().T.copy()
                    params[f"b{j}"]=layer.bias.numpy().copy()
                np.savez_compressed(path,**params)
    xtest,ytest=samples["test"]
    with np.load(path) as model:
        prob=predictions(xtest,model)
        threshold=float(np.quantile(predictions(samples["tune"][0],model)[:,1],.85))
    alert=prob[:,1]>=threshold
    buckets=zone(x)
    prior=y[:,:3].mean(0)
    table=np.stack([(y[buckets==b,:3].sum(0)+12*prior)/((buckets==b).sum()+12) for b in range(36)])
    def describe(mask):
        return dict(passes=int(sum(mask)),losses=int(ytest[mask,0].sum()),dangerous=int(ytest[mask,1].sum()),
                    chances_created=int(ytest[mask,2].sum()),goals_against=int(ytest[mask,3].sum()),goals_for=int(ytest[mask,4].sum()),
                    dangerous_rate=float(ytest[mask,1].mean()),predicted_rate=float(prob[mask,1].mean()))
    c=dict(all=describe(np.ones(len(alert),bool)),high=describe(alert),others=describe(~alert),
           brier=((prob-ytest[:,:3])**2).mean(0).tolist(),
           zone_brier=((table[zone(xtest)]-ytest[:,:3])**2).mean(0).tolist(),
           base_brier=((prior-ytest[:,:3])**2).mean(0).tolist())
    usable=(c["high"]["dangerous_rate"]>=2*c["all"]["dangerous_rate"] and c["high"]["passes"]>=40
            and c["brier"][1]<min(c["base_brier"][1],c["zone_brier"][1]))
    config=dict(path=str(path.relative_to(ROOT)),sha256=sha256(path.read_bytes()).hexdigest(),threshold=threshold)
    save(OUT/"calibration.json",dict(usable=usable,config=config,holdout=c))
    print("reserved pass forecasts",usable,c,flush=True)


if __name__=="__main__":
    main()
