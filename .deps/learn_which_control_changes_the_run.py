"""Distill the reference's physical action, grouping already held movements and sprint with hold."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from action_availability import held_buttons
from collect_hard_context_examples import OUT as SOURCE,folders
from compare_clean_defenses import frozen_json
from demonstration_scout import weights
from hard_demonstration_read import encode,predict
from hard_evals import TRIALS,check,read,signature
from match_store import load_match,save
from mirrored_scout import REFLECT,REMAP
from player_context import ACTION_KEYS,KEY_TO_ACTION
from qualify_inkling import ROOT


OUT=TRIALS/"cover-at-first-box-disagreement-v1"/"learning-changes-of-control"
HOLD=ACTION_KEYS.index("5")
REPEATED=set("12346789r")


def duplicates(s,flip=False):
    keys=REPEATED.intersection(held_buttons(s)) if s["mode"]=="normal" else set()
    return [ACTION_KEYS.index(REFLECT.get(k,k) if flip else k) for k in keys]


def history(rows):
    result=[]
    for row in rows:
        key=row["reply"]
        keep=key in REPEATED and row["state"]["mode"]=="normal" and key in held_buttons(row["state"])
        result.append(dict(row,reply="5",action=KEY_TO_ACTION["5"]) if keep else row)
    return result


def merge(values,dup,temperature=1.0):
    result=np.asarray(values,dtype=np.float32).copy()
    if dup:
        result[HOLD]=temperature*np.logaddexp.reduce(result[[HOLD,*dup]]/temperature)
        result[dup]=-1.e3
    return result


def context(s,prior_rows,scout,spatial):
    x,base,flip=encode(s,history(prior_rows),scout,spatial)
    dup=duplicates(s,flip)
    # Keep a finite prior for regularization and explicitly mask the unavailable output classes.
    base=merge(base,dup).clip(-25,25)
    mask=np.ones(len(ACTION_KEYS),bool)
    mask[dup]=False
    return x,base,flip,mask


def pack(job):
    split,p=job
    oldcfg=read(SOURCE/"model.json")
    old,spatial=(weights(v["path"],v["sha256"]) for v in (oldcfg,oldcfg["spatial"]))
    g=load_match(p)
    rs=g["decisions"]
    f=g["features"]["demonstration_scout"]
    scout=weights(f["path"],f["sha256"])
    with np.load(SOURCE/split/(p.stem+".npz")) as data:
        labels=zip(data["ticks"],data["logits"].astype(np.float32),strict=True)
        result=[]
        for t,teacher in labels:
            s=rs[t]["state"]
            prior=rs[max(0,t-4):t]
            x,base,flip,mask=context(s,prior,scout,spatial)
            ox,ob,of=encode(s,prior,scout,spatial)
            check(of==flip,"Reflection changed")
            prior_logits=predict(ox,ob,old)
            if flip:
                teacher=teacher[REMAP]
            dup=duplicates(s,flip)
            truth=int(teacher.argmax())
            truth=HOLD if truth in dup else truth
            target=merge(teacher,dup,1.7)
            previous=int(prior_logits.argmax())
            previous=HOLD if previous in dup else previous
            pooled=int(merge(prior_logits,dup).argmax())
            result.append((x,base,target,mask,truth,previous,pooled,g["seed"],s["possession"][0]))
    return result


def main():
    import torch
    from torch import nn
    torch.set_num_threads(2)
    torch.manual_seed(679840)
    sets=folders()
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),labels=signature(SOURCE/"design.json"),
        old_model=signature(SOURCE/"model.json"),seeds={k:[int(p.stem[6:]) for p in v] for k,v in sets.items()},
        method="Use the reference's recorded legal action rankings. In open play, collapse the existing held "
        "direction and already active sprint into the same physical class as hold. Apply the same mapping to "
        "each historical input using its own sticky state. Train the student on the physical class of the "
        "reference's actual best input and on the pooled soft preferences. Choose one epoch by tuning loss. "
        "Compare on independent test matches with both the original hard ranker and pooling that ranker's "
        "output without retraining. Keep the original architecture and optimizer. Require improved physical "
        "top choice on all and defensive test states over both baselines before using this ranker in coaching."))
    records={}
    with ProcessPoolExecutor(3) as pool:
        for name,paths in sets.items():
            records[name]=[row for batch in pool.map(pack,[(name,p) for p in paths]) for row in batch]
    data={}
    mean=np.stack([r[0] for r in records["train"]]).mean(0)
    scale=np.stack([r[0] for r in records["train"]]).std(0).clip(.05)
    for name,rs in records.items():
        x,base,target,valid,truth=(torch.from_numpy(np.stack([r[i] for r in rs])) for i in range(5))
        x=((x-torch.from_numpy(mean))/torch.from_numpy(scale)).clamp(-7,7)
        data[name]=(x,base,target,valid,truth)
    x,base,target,valid,truth=data["train"]
    net=nn.Sequential(nn.Linear(x.shape[1],128),nn.ReLU(),nn.Linear(128,80),nn.ReLU(),nn.Linear(80,19))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    w=nn.Parameter(torch.tensor(.7))
    opt=torch.optim.AdamW([*net.parameters(),w],lr=.001,weight_decay=.012)
    def loss(d):
        a,b,soft,mask,y=d
        correction=net(a)
        scores=(correction+w*b).masked_fill(~mask,-1000.)
        ce=nn.functional.cross_entropy
        return .55*ce(scores,y)+.45*ce(scores/1.7,(soft/1.7).softmax(-1))*1.7+.001*correction.square().mean()
    best=float("inf")
    for epoch in range(30):
        for idx in torch.randperm(len(x)).split(192):
            l=loss([v[idx] for v in data["train"]])
            opt.zero_grad()
            l.backward()
            opt.step()
        with torch.no_grad():
            vl=loss(data["tune"]).item()
        if vl<best:
            best=vl
            params=dict(mean=mean,scale=scale,prior_weight=w.item(),epoch=epoch+1)
            for j,layer in enumerate(net[::2]):
                params["w"+str(j)]=layer.weight.detach().numpy().T.copy()
                params["b"+str(j)]=layer.bias.detach().numpy().copy()
    dest=OUT/"physical-actions.npz"
    np.savez_compressed(dest,**params)
    reports={}
    for name,rs in records.items():
        p=predict(np.stack([r[0] for r in rs]),np.stack([r[1] for r in rs]),params)
        pred=np.where(np.stack([r[3] for r in rs]),p,-1000.).argmax(-1)
        y,old,pool,seeds,sides=(np.array([r[i] for r in rs]) for i in range(4,9))
        def grade(mask):
            return dict(cases=int(mask.sum()),matches=int(len(np.unique(seeds[mask]))),
                previous=int(((old==y)&mask).sum()),pooled=int(((pool==y)&mask).sum()),learned=int(((pred==y)&mask).sum()))
        reports[name]={k:grade(m) for k,m in (("all",np.ones(len(rs),bool)),("defense",sides==1),("ours",sides==0),("loose",sides==-1))}
    passed=all(v["learned"]>max(v["previous"],v["pooled"]) for k,v in reports["test"].items() if k in ("all","defense"))
    save(OUT/"result.json",dict(qualified=passed,epoch=int(params["epoch"]),model=signature(dest),scores=reports))
    print("Held-out physical plan agreement",reports["test"],passed,flush=True)


if __name__=="__main__":
    main()
