"""Add a first-touch location label for the runner involved in a confirmed offside."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from fit_receiver_offside_risk import OUT as BASE, stats
from match_store import load_match, save
from offside_attempt import initial_request
from onside_passing import POWER
from passing_targets import held_key
from tactical_context import xy

OUT=BASE/"at-whistle"

def involved(path_and_ref):
    from math import dist
    path,ref=map(Path,path_and_ref)
    g=load_match(path);rows=g["decisions"]+[dict(state=g["final_state"])]
    calls={e["decision"] for e in json.loads(ref.read_text())["offsides"] if e["awarded_to"]==1}
    res=[];end=0
    for i,r in enumerate(rows[:-1]):
        s=r["state"];k=r["reply"];n=s["active"]
        if i<end or k not in POWER or not initial_request(rows,i):continue
        y=11;who=-1
        for j in range(i+1,min(len(rows),i+56)):
            z=rows[j]["state"];end=j
            if j-1 in calls:
                y=12
                before=rows[j-1]["state"];ball=xy(before["ball"])
                near=sorted((dist(ball,xy(q))*54.4,t) for t,(q,on) in enumerate(zip(before["ours"],before["ours_active"])) if on)
                if near[0][0]<=3 and near[1][0]-near[0][0]>=1 and near[0][1]!=n:who=near[0][1]
                break
            side,shirt=z["possession"]
            if z["mode"]!="normal" or z["score"]!=s["score"] or side==1:break
            if side==0 and shirt!=n:y=shirt;break
            if rows[j].get("reply") in (*POWER,"s") and initial_request(rows,j):break
        if n and held_key(s) and r.get("proposed_reply",k)==k and (y>=11 or (s["ours_active"][y] and y!=n)):res.append((y,who))
    return res

def run():
    import torch
    from torch import nn
    OUT.mkdir(exist_ok=True)
    spec=json.loads((BASE/"sample.json").read_text())
    metadata=dict(sample=str(BASE/"sample.json"),method="Treat a clearly isolated teammate within 3 m of the ball one tick before a native offside whistle as a weak runner label. In ambiguous cases only supervise the referee call. Optimize the pass outcomes and binary whistle likelihood together. Freeze threshold on tuning games using the unchanged precision and sensitivity gates.",gate=spec["criterion"])
    save(OUT/"design.json",metadata);groups={}
    for name,paths in spec["groups"].items():
        with np.load(BASE/(name+".npz")) as f:x,m,y=(f[k] for k in ("x","m","y"))
        path=OUT/(name+"-touch.npz")
        if not path.exists():
            with ProcessPoolExecutor(max_workers=2) as pool:
                extra=np.asarray([r for a in pool.map(involved,paths) for r in a])
            assert np.array_equal(y,extra[:,0])
            np.savez_compressed(path,who=extra[:,1])
        with np.load(path) as f:who=f["who"]
        groups[name]=(x,m,y,who);print(name,"clear pre-whistle contacts",int((who>=0).sum()),"/",int((y==12).sum()),flush=True)
    x,m,_,_=groups["train"];mean=x[m].mean(0);scale=x[m].std(0).clip(.05)
    def tensors(d):
        a,b,c,w=d
        return tuple(torch.as_tensor(v) for v in (np.clip((a-mean)/scale,-8,8),b,c,w))
    tr=tensors(groups["train"]);val=tensors(groups["tune"])
    torch.set_num_threads(2);torch.manual_seed(77298)
    net=nn.Sequential(nn.Linear(x.shape[-1],48),nn.ReLU(),nn.Linear(48,32),nn.ReLU(),nn.Linear(32,2))
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    def losses(group):
        a,m,y,w=group;z=net(a)
        scores=torch.cat((z[...,0],z[:,:11,1]),1).masked_fill(~torch.cat((m,m[:,:11]),1),-1.e5)
        lp=scores.log_softmax(1);true=lp.gather(1,y.clamp(max=11)[:,None])[:,0];off=torch.logsumexp(lp[:,12:],1)
        offender=lp.gather(1,(12+w.clamp(min=0))[:,None])[:,0]
        event=-torch.where(y==12,off,torch.logsumexp(lp[:,:12],1)).mean()
        receipt=-torch.where(y==12,torch.where(w>=0,offender,off),true).mean()
        return receipt,event
    path=OUT/"model.npz";best=float("inf")
    for ep in range(30):
        for ix in torch.randperm(len(tr[0])).split(160):
            opt.zero_grad();r,e=losses([v[ix] for v in tr]);(r+3*e).backward();opt.step()
        with torch.no_grad():
            r,e=losses(val);metric=float(e)
            if metric>=best:continue
            best=metric;params=dict(mean=mean,scale=scale)
            for j,l in enumerate(net[::2]):
                params[f"w{j}"]=l.weight.numpy().T.copy();params[f"b{j}"]=l.bias.numpy().copy()
            np.savez_compressed(path,**params)
    with np.load(path) as weights:
        grid=[(v,stats(groups["tune"][:3],weights,v)) for v in (.10,.12,.15,.18,.20,.22,.25,.30,.35,.40,.45,.50,.60)]
        choices=[(v,r) for v,r in grid if r["precision"]>=.25 and r["confirmed"]>=8]
        if not choices:
            save(OUT/"validation.json",dict(passed=False,tuning=grid));print("no qualifying alert threshold",flush=True);return
        cut,tuning=max(choices,key=lambda a:(a[1]["recall"],a[1]["precision"]))
        result=stats(groups["test"][:3],weights,cut)
    passed=result["confirmed"]>=8 and result["precision"]>=.20 and result["recall"]>=.12
    save(OUT/"validation.json",dict(cut=cut,tuning=tuning,test=result,passed=passed,path=str(path.relative_to(BASE.parents[3])),sha256=sha256(path.read_bytes()).hexdigest()))
    print(passed,cut,tuning,result,flush=True)
if __name__=="__main__":run()
