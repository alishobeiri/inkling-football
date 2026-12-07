"""Distill the next native input after an actually executed demonstrator kick."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from kick_memory import KICKS,corrected,vector
from match_store import save
from player_context import ACTION_KEYS

RUN=ROOT/"runs/tinker-imitation"
BASE=RUN/"scout-corrected-goal-search"
OUT=RUN/"kick-memory"


def collect(paths,scout):
    data=[];fields=scout["fields"].tolist()
    for p in paths:
        a=np.load(p);x=a["x"];y=a["y"]
        executed=a["executed"] if "executed" in a else y
        assert fields==a["fields"].tolist()
        z=np.clip((x-scout["mean"])/scout["scale"],-8,8)
        for i in range(3):z=np.maximum(0,z@scout[f"w{i}"]+scout[f"b{i}"])
        logits=z@scout["w3"]+scout["b3"]
        eligible=((executed[:-1]==y[:-1]) & (x[:-1,fields.index("@ owns ball")]==1) &
                  (x[:-1,fields.index("open play")]==1) & (x[1:,fields.index("open play")]==1) &
                  (x[1:,fields.index("opponent owns ball")]==0))
        for ki,key in enumerate(KICKS):
            ids=np.where(eligible & (executed[:-1]==ACTION_KEYS.index(key)))[0]+1
            if not len(ids):continue
            counts=[]
            for tick in ids:
                count=1
                while count<4 and tick-count-1>=0 and executed[tick-count-1]==executed[tick-1]:count+=1
                counts.append(count)
            v=vector(x[ids],x[ids-1],logits[ids],np.full(len(ids),ki),counts,fields)
            data.append((v,logits[ids],y[ids],np.full(len(ids),ki)))
    return tuple(np.concatenate(group) for group in zip(*data))


def fit():
    torch.manual_seed(704);torch.set_num_threads(2)
    split=json.loads((ROOT/"runs/training-reference/tamakeri-medium/imitation-split.json").read_text())
    tr=[];val=[];test=[]
    for group in ("observations","corrections","corrections-two"):
        paths=sorted((RUN/group).glob("seed-*.npz"))
        if group=="observations":
            tr+=paths[:12];val+=paths[12:16];test+=paths[16:]
            assert [int(p.stem.split("-")[1]) for p in paths[16:]]==split["validation"]
        elif group=="corrections":
            tr+=paths[:-4];val+=paths[-4:]
        else:
            tr+=paths[:-12];val+=paths[-12:-8];test+=paths[-8:]
    assert len({p.stem for p in tr+val+test})==len(tr+val+test)
    save(OUT/"design.json",dict(train=[p.stem for p in tr],tune=[p.stem for p in val],test=[p.stem for p in test],
         target="Demonstrator's next native input after the previous actual button matched its kick, in open play."))
    info=json.loads((BASE/"features.json").read_text())["demonstration_scout"]
    with np.load(ROOT/info["path"]) as scout:
        train,tune,testing=(collect(v,scout) for v in (tr,val,test))
    x,usual,y,_=train;mean=x.mean(0);scale=np.maximum(.05,x.std(0))
    def tensors(data):
        x,u,y,_=data
        return torch.from_numpy(np.clip((x-mean)/scale,-8,8)),torch.from_numpy(u),torch.from_numpy(y).long()
    xt,ut,yt=tensors(train);xv,uv,yv=tensors(tune)
    network=nn.Sequential(nn.Linear(x.shape[1],96),nn.ReLU(),nn.Linear(96,64),nn.ReLU(),nn.Linear(64,19))
    nn.init.zeros_(network[-1].weight);nn.init.zeros_(network[-1].bias)
    opt=torch.optim.AdamW(network.parameters(),lr=.001,weight_decay=.02)
    best=float("inf");path=OUT/"next-input.npz"
    for epoch in range(22):
        for idx in torch.randperm(len(xt)).split(192):
            delta=network(xt[idx])
            loss=nn.functional.cross_entropy(ut[idx]+delta,yt[idx])+.008*delta.square().mean()
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            nll=nn.functional.cross_entropy(uv+network(xv),yv).item()
            if nll<best:
                best=nll
                m=dict(mean=mean,scale=scale)
                for i,l in enumerate(network[::2]):
                    m[f"w{i}"]=l.weight.numpy().T.copy();m[f"b{i}"]=l.bias.numpy().copy()
                assert np.allclose(corrected(tune[0][:40],tune[1][:40],m),(uv[:40]+network(xv[:40])).numpy(),atol=.0001)
                np.savez_compressed(path,**m)
    with np.load(path) as data:
        v,original,labels,keys=testing
        predicted=corrected(v,original,data)
    def results(mask):
        return dict(positions=int(sum(mask)),prior=float(np.mean(original[mask].argmax(1)==labels[mask])),
                    memory=float(np.mean(predicted[mask].argmax(1)==labels[mask])))
    audit=dict(train=len(x),tune=len(xv),held_out=dict(all=results(np.ones(len(v),bool)),
                           **{k:results(keys==i) for i,k in enumerate(KICKS)}))
    save(OUT/"held-out.json",audit)
    save(OUT/"model.json",dict(path=str(path.relative_to(ROOT)),sha256=sha256(path.read_bytes()).hexdigest()))
    print(audit,flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True);fit()
