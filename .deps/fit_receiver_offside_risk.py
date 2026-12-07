"""Calibrate additional offside alerts on pass attempts that survived the existing pre-kick review."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
import json
import numpy as np
from label_offside_attempts import BASE, OUT as HIST
from match_store import load_match, save
from offside_attempt import initial_request
from onside_passing import POWER
from passing_targets import held_key
from receiver_offside_risk import encode, probabilities

OUT=HIST/"possible-receivers"

def plan():
    # Use a single trajectory per seed and difficulty. Never split a seed across sets.
    by_seed={}
    for stage in sorted(BASE.glob("**/development/referee")):
        if stage.parent.parent==OUT or "final-reception" in stage.parts:continue
        for ref in sorted(stage.glob("*-usual-match-*.json")):
            level,_,_,seed=ref.stem.split("-")
            path=stage.parent/level/"usual"/f"match-{seed}.json"
            if path.exists():by_seed.setdefault(int(seed),{}).setdefault(level,(path,ref))
    for stage in ("development","confirmation"):
        folder=HIST/"complete-review"/stage
        for ref in sorted((folder/"referee").glob("*-guard-match-*.json")):
            level,_,_,seed=ref.stem.split("-")
            by_seed.setdefault(int(seed),{})[level]=(folder/level/"guard"/f"match-{seed}.json",ref)
    seeds=sorted(by_seed)
    test={s for s in seeds if 16245<=s<=16284}
    pool=[s for s in seeds if s not in test]
    np.random.default_rng(77298).shuffle(pool)
    groups={"train":pool[len(pool)//5:],"tune":pool[:len(pool)//5],"test":sorted(test)}
    return {k:[[str(p),str(r)] for seed in ss for p,r in by_seed[seed].values()] for k,ss in groups.items()}

def one(pair):
    path,ref=map(Path,pair)
    g=load_match(path);rows=g["decisions"]+[dict(state=g["final_state"])]
    whistles={e["decision"] for e in json.loads(ref.read_text())["offsides"] if e["awarded_to"]==1}
    end=0
    data=[]
    for i,r in enumerate(rows[:-1]):
        k=r["reply"];s=r["state"]
        if i<end or k not in POWER or not initial_request(rows,i):continue
        n=s["active"];outcome=11
        for j in range(i+1,min(len(rows),i+56)):
            z=rows[j]["state"];end=j
            if j-1 in whistles:outcome=12;break
            side,shirt=z["possession"]
            if z["mode"]!="normal" or z["score"]!=s["score"] or side==1:break
            if side==0 and shirt!=n:outcome=shirt;break
            if rows[j].get("reply") in (*POWER,"s") and initial_request(rows,j):break
        if not n or not held_key(s) or r.get("proposed_reply",k)!=k:continue
        x,m=encode(rows,i,k)
        if outcome<11 and not m[outcome]:continue
        data.append((x,m,outcome))
    return data

def arrays(paths):
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[v for game in pool.map(one,paths) for v in game]
    return tuple(np.asarray(a) for a in zip(*rows))

def stats(data,weights,cut):
    x,m,y=data
    risk,_=probabilities(x,m,weights);a=risk>=cut;hit=a&(y==12)
    return dict(attempts=len(y),offsides=int((y==12).sum()),alerts=int(a.sum()),confirmed=int(hit.sum()),
                precision=round(float(hit.sum()/max(1,a.sum())),4),recall=round(float(hit.sum()/max(1,(y==12).sum())),4),
                alerted_completions=int((a&(y<11)).sum()))

def run():
    import torch
    from torch import nn
    OUT.mkdir(exist_ok=True)
    groups=plan();manifest=OUT/"sample.json";files={k:len(v) for k,v in groups.items()}
    spec=dict(groups=groups,criterion="On the tuning matches select the highest recall at >=25% precision and at least eight true offside calls. Freeze that threshold. In held-out incumbent matches require at least eight more correct warnings, 20% precision and 12% recall before testing a prompt in gameplay. Exclude previous pass replacements and kicks without a held heading.")
    if manifest.exists():assert json.loads(manifest.read_text())==spec
    else:save(manifest,spec)
    data={}
    for name,paths in groups.items():
        f=OUT/(name+".npz")
        if not f.exists():
            x,m,y=arrays(paths)
            np.savez_compressed(f,x=x,m=m,y=y)
        with np.load(f) as a:data[name]=tuple(a[k] for k in ("x","m","y"))
        print(name,files[name],len(data[name][2]),flush=True)
    x,m,_=data["train"]
    mean=x[m].mean(axis=0);scale=x[m].std(axis=0).clip(.05)
    def tensors(d):
        a,b,c=d
        return tuple(torch.as_tensor(v) for v in (np.clip((a-mean)/scale,-8,8),b,c))
    tr=tensors(data["train"]);val=tensors(data["tune"])
    torch.set_num_threads(2);torch.manual_seed(77298)
    net=nn.Sequential(nn.Linear(x.shape[-1],48),nn.ReLU(),nn.Linear(48,32),nn.ReLU(),nn.Linear(32,2))
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    def loss(group):
        a,mask,y=group;z=net(a);score=torch.cat((z[...,0],z[:,:11,1]),1)
        score=score.masked_fill(~torch.cat((mask,mask[:,:11]),1),-1e5)
        logp=score.log_softmax(dim=1)
        selected=logp.gather(1,y[:,None].clamp(max=11))[:,0]
        return -torch.where(y==12,torch.logsumexp(logp[:,12:],dim=1),selected).mean()
    best=float("inf");model_path=OUT/"receiver-risk.npz"
    for epoch in range(32):
        for ix in torch.randperm(len(tr[0])).split(160):
            opt.zero_grad();cost=loss([a[ix] for a in tr]);cost.backward();opt.step()
        with torch.no_grad():
            cost=float(loss(val))
            if cost<best:
                best=cost;params=dict(mean=mean,scale=scale)
                for j,l in enumerate(net[::2]):
                    params[f"w{j}"]=l.weight.numpy().T.copy();params[f"b{j}"]=l.bias.numpy().copy()
                np.savez_compressed(model_path,**params)
    with np.load(model_path) as weights:
        grid=[(v,stats(data["tune"],weights,v)) for v in (.10,.12,.15,.18,.20,.22,.25,.30,.35,.40,.45,.50,.60)]
        eligible=[(v,r) for v,r in grid if r["confirmed"]>=8 and r["precision"]>=.25]
        if not eligible:
            save(OUT/"validation.json",dict(passed=False,tuning=grid));print("no tuning threshold",flush=True);return
        cut,tune=max(eligible,key=lambda a:(a[1]["recall"],a[1]["precision"]))
        test=stats(data["test"],weights,cut)
    passed=test["confirmed"]>=8 and test["precision"]>=.20 and test["recall"]>=.12
    save(OUT/"validation.json",dict(passed=passed,path=str(model_path.relative_to(BASE.parents[1])),sha256=sha256(model_path.read_bytes()).hexdigest(),cut=cut,tune=tune,test=test))
    print(passed,cut,tune,test,flush=True)
if __name__=="__main__":run()
