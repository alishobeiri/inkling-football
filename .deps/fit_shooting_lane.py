"""Validate advance warning and the projected goal-line crossing of fast opposing shots."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

from audit_running_balls import fixtures
from branch_box_approach import OUT as BOX, ROOT,SCENARIO,groups
from match_store import load_match,save
from shooting_lane import eligible,features,metres,predictions

OUT=BOX.parent/"anticipate-shot"
LOOKAHEAD=12


def archive():
    reserved={p.name for p in fixtures()+groups()["test"]}
    found={}
    for when in ("development","confirmation"):
        for mode in ("original","usual"):
            for config in sorted(BOX.parent.glob(f"*/{when}/{mode}/settings.json")):
                s=json.loads(config.read_text())
                if s["scenario"]!=SCENARIO or s["interval"]!=1:
                    continue
                for p in config.parent.glob("match-*.json"):
                    if int(p.stem.split("-")[-1])<12000 and p.name not in reserved:
                        found.setdefault(p.name,p)
    return sorted(found.values(),key=lambda p:int(p.stem.split("-")[-1]))


def release(rows,i):
    s,z=rows[i-1]["state"],rows[i]["state"]
    if s["mode"]!="normal" or z["mode"]!="normal" or s["possession"][0]!=1 or z["possession"][0]!=-1:
        return None
    x,y=metres(z["ball"])
    vx,vy=metres(z["ball_direction"])
    if vx>=-1.0 or not 0<(x+54.4)/-vx<=30:
        return None
    at_goal=y+(x+54.4)/-vx*vy
    if abs(at_goal)>5.4:
        return None
    return at_goal


def sample(p):
    g=load_match(p)
    rows=g["decisions"]+[dict(state=g["final_state"])]
    shots={i:v for i in range(1,len(rows)) if (v:=release(rows,i)) is not None}
    goals=[i for i in range(1,len(rows)) if rows[i]["state"]["score"][1]>rows[i-1]["state"]["score"][1]]
    linked=set()
    for i in shots:
        for j in range(i+1,min(len(rows),i+35)):
            z=rows[j]["state"]
            if j in goals:
                linked.add(j)
                break
            if z["mode"]!="normal" or z["possession"][0]==0:
                break
    xs,ys=[],[]
    for i in range(0,len(rows)-LOOKAHEAD,3):
        s=rows[i]["state"]
        if not eligible(s):
            continue
        t=None
        for j in range(i+1,i+LOOKAHEAD+1):
            if j in shots:
                t=j
                break
            z=rows[j]["state"]
            if z["mode"]!="normal" or z["score"]!=s["score"] or z["possession"]!=s["possession"]:
                break
        sign=-1 if s["ball"][1]<0 else 1
        xs.append(features(s))
        ys.append([int(t is not None),0 if t is None else shots[t]*sign/4.])
    return (np.asarray(xs,np.float32),np.asarray(ys,np.float32),
            dict(games=1,scored_against=len(goals),linked_goals=len(linked),fast_releases=len(shots)))


def main():
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(2)
    torch.manual_seed(70291)
    OUT.mkdir(exist_ok=True)
    base=archive()
    assert len(base)>=250
    tune=base[::6]
    groups_by_match=dict(train=[p for p in base if p not in tune],tune=tune,test=fixtures())
    save(OUT/"design.json",dict(sets={k:[p.name for p in paths] for k,paths in groups_by_match.items()},
         method="Predict whether the same opposing carrier releases a fast ball aimed within 5.4 metres of "
         "goal centre within 1.2 seconds, and where along the goal line its initial direction points. "
         "Train on other medium games and test on a separate 160. No future state enters the inputs. "
         "Choose the alert threshold at the 90th percentile of tuning predictions. Use the warning if the "
         "test alert rate of true releases is at least twice prevalence and probability beats constant Brier. "
         "Use the predicted side only if it beats aiming at goal centre on the held-out releases."))
    data={}
    counts={}
    for group,paths in groups_by_match.items():
        with ProcessPoolExecutor(max_workers=4) as pool:
            batches=list(pool.map(sample,paths))
        data[group]=tuple(np.concatenate([b[k] for b in batches if len(b[k])]) for k in (0,1))
        counts[group]=sum((Counter(b[2]) for b in batches),Counter())
        print(group,len(data[group][0]),counts[group],flush=True)
    x,y=data["train"]
    mean=x.mean(0)
    scale=x.std(0).clip(.06)
    def prep(group):
        a,b=data[group]
        return torch.from_numpy(((a-mean)/scale).clip(-6,6)),torch.from_numpy(b)
    tx,ty=prep("train")
    vx,vy=prep("tune")
    net=nn.Sequential(nn.Linear(x.shape[1],80),nn.ReLU(),nn.Linear(80,48),nn.ReLU(),nn.Linear(48,2))
    opt=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.01)
    def loss(z,b):
        positive=b[:,0]>0
        prob=F.binary_cross_entropy_with_logits(z[:,0],b[:,0])
        return prob+.20*F.smooth_l1_loss(z[positive,1],b[positive,1]) if positive.any() else prob
    best=float("inf")
    path=OUT/"shot.npz"
    for epoch in range(30):
        for ids in torch.randperm(len(tx)).split(384):
            opt.zero_grad()
            loss(net(tx[ids]),ty[ids]).backward()
            opt.step()
        with torch.no_grad():
            val=float(loss(net(vx),vy))
            if val<best:
                best=val
                params=dict(mean=mean,scale=scale)
                for j,layer in enumerate(net[::2]):
                    params[f"w{j}"]=layer.weight.numpy().T.copy()
                    params[f"b{j}"]=layer.bias.numpy().copy()
                np.savez_compressed(path,**params)
    with np.load(path,allow_pickle=False) as model:
        threshold=float(np.quantile(predictions(data["tune"][0],model)[0],.90))
        a,b=data["test"]
        pr,aim=predictions(a,model)
    alert=pr>=threshold
    positive=b[:,0]>0
    yloc=b[:,1]*4
    high=alert&positive
    stats=dict(examples=len(a),events=int(positive.sum()),alerts=int(alert.sum()),alert_events=int(high.sum()),
               prevalence=float(positive.mean()),precision=float(positive[alert].mean()),
               recall=float(high.sum()/sum(positive)),brier=float(((pr-b[:,0])**2).mean()),
               prior_brier=float(((y[:,0].mean()-b[:,0])**2).mean()),
               alert_aim_mae=float(abs(aim[high]-yloc[high]).mean()),alert_centre_mae=float(abs(yloc[high]).mean()))
    cfg=dict(path=str(path.relative_to(ROOT)),sha256=sha256(path.read_bytes()).hexdigest(),threshold=threshold)
    save(OUT/"calibration.json",dict(counts=counts,stats=stats,config=cfg,
         warning=stats["precision"]>=2*stats["prevalence"] and stats["brier"]<stats["prior_brier"],
         use_aim=stats["alert_aim_mae"]<stats["alert_centre_mae"]))
    print(stats,flush=True)


if __name__=="__main__":
    main()
