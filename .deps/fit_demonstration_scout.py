"""Fit a small football action estimator from recorded examples, with optional on-policy corrections."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from demonstration_context import TACTICS
from match_store import save
from player_context import ACTION_KEYS

RUN=ROOT/"runs/tinker-imitation"


def load(paths):
    x=[]; y=[]
    for p in paths:
        with np.load(p) as a:
            x.append(a["x"]);y.append(a["y"])
            names=a["fields"].tolist()
    return np.concatenate(x),np.concatenate(y),names


def mirrored(x,y,fields):
    reflect={"1":"7","2":"8","3":"9","7":"1","8":"2","9":"3"}
    values=x.copy()
    for i,name in enumerate(fields):
        if "below" in name or "downward" in name:
            values[:,i]*=-1
        if name.startswith("direction held ") and name[-1] in reflect:
            values[:,i]=x[:,fields.index(name[:-1]+reflect[name[-1]])]
    remap=np.array([ACTION_KEYS.index(reflect.get(k,k)) for k in ACTION_KEYS])
    return values,remap[y]


def fit(name,corrections,motion=False):
    torch.set_num_threads(3)
    torch.manual_seed(31)
    source=ROOT/"runs/training-reference/tamakeri-medium/imitation-split.json"
    split=json.loads(source.read_text())
    data_root=RUN/"motion" if motion else RUN
    paths=[data_root/"observations"/f"seed-{s}.npz" for s in split["training"]]
    for collection in corrections:
        design=json.loads((RUN/collection/"design.json").read_text())
        paths.extend(data_root/collection/f"seed-{s}.npz" for s in design["seeds"])
    x,y,names=load(paths)
    xv,yv,_=load([data_root/"observations"/f"seed-{s}.npz" for s in split["validation"]])
    xx,yy=mirrored(x,y,names)
    x=np.concatenate((x,xx)); y=np.concatenate((y,yy))
    mean=x.mean(axis=0);scale=np.maximum(x.std(axis=0),.05)
    norm=lambda a:torch.from_numpy(np.clip((a-mean)/scale,-8,8))
    x=norm(x);xv=norm(xv);y=torch.from_numpy(y).long();yv=torch.from_numpy(yv).long()
    model=nn.Sequential(nn.Linear(len(names),128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),
                        nn.Linear(128,96),nn.ReLU(),nn.Linear(96,19))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    best=float("inf")
    folder=RUN/name;folder.mkdir(exist_ok=True)
    output=folder/"scout.npz"
    history=[]
    # Validation uses four whole demonstrations with no shared seeds.
    for epoch in range(26):
        for indices in torch.randperm(len(x)).split(512):
            loss=nn.functional.cross_entropy(model(x[indices]),y[indices])
            optimizer.zero_grad();loss.backward();optimizer.step()
        with torch.no_grad():
            val=model(xv)
            nll=float(nn.functional.cross_entropy(val,yv))
            acc=float((val.argmax(1)==yv).float().mean())
            history.append(dict(epoch=epoch+1,loss=nll,accuracy=acc))
            if nll < best:
                best=nll
                coeff={"mean":mean,"scale":scale,"fields":np.array(names)}
                for i,layer in enumerate(model[::2]):
                    coeff[f"w{i}"]=layer.weight.detach().numpy().T.copy()
                    coeff[f"b{i}"]=layer.bias.detach().numpy().copy()
                np.savez_compressed(output,**coeff)
    audit=dict(training_games=len(paths),validation_games=len(split["validation"]),training_examples=len(y)//2,
               validation_examples=len(yv),history=history,selected=min(history,key=lambda p:p["loss"]))
    save(folder/"fit.json",audit)
    cfg={"path":str(output.relative_to(ROOT)),"sha256":sha256(output.read_bytes()).hexdigest()}
    if motion:
        cfg["geometry"]="team_motion"
    save(folder/"features.json",{"demonstration_scout":cfg})
    (folder/"tactics.txt").write_text(TACTICS+" The estimates come from a successful player's past matches. "
          "Prefer the demonstrated button unless the alternative fits the immediate situation better.\n")
    print(name,audit["selected"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name");p.add_argument("--corrections",nargs="*")
    p.add_argument("--motion",action="store_true")
    a=p.parse_args();fit(a.name,[] if a.corrections is None else a.corrections or ["corrections"],a.motion)
