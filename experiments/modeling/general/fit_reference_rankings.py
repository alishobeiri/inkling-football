"""Distill the reference's legal defensive rankings and benchmark them against the usual football adviser."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_store import save
from player_context import ACTION_KEYS

SOURCE=ROOT/"runs/tinker-imitation/defensive-reference-rankings"
OUT=SOURCE/"fit"


def load(seeds):
    xs, teachers, priors = [], [], []
    for seed in seeds:
        with np.load(SOURCE/f"seed-{seed}.npz",allow_pickle=False) as a:
            xs.append(a["x"]);teachers.append(a["teacher"]);priors.append(a["scout"])
            fields=a["fields"].tolist()
    prior=np.concatenate(priors)
    return (np.column_stack((np.concatenate(xs),prior)),torch.from_numpy(np.concatenate(teachers)),
            torch.from_numpy(prior),fields+["usual "+key for key in ACTION_KEYS])


def evaluate(logits, teacher):
    targets=(teacher/1.5).softmax(-1)
    return dict(top_one=float((logits.argmax(-1)==teacher.argmax(-1)).float().mean()),
                top_two=float((logits.topk(2).indices==teacher.argmax(-1)[:,None]).any(-1).float().mean()),
                cross_entropy=float(-(targets*logits.log_softmax(-1)).sum(-1).mean()))


def train():
    torch.set_num_threads(3);torch.manual_seed(781)
    split=json.loads((SOURCE/"design.json").read_text())
    assert set(split["training"]).isdisjoint(split["validation"])
    x,t,_,fields=load(split["training"])
    xv,tv,prior,other_fields=load(split["validation"]);assert fields==other_fields
    mean=x.mean(0);scale=np.maximum(x.std(0),.05)
    def normal(a):
        return torch.from_numpy(np.clip((a-mean)/scale,-8,8))
    x=normal(x);xv=normal(xv)
    labels=.7*(t/1.5).softmax(-1)+.3*nn.functional.one_hot(t.argmax(-1),19).float()
    model=nn.Sequential(nn.Linear(len(fields),160),nn.ReLU(),nn.Linear(160,128),nn.ReLU(),
                        nn.Linear(128,96),nn.ReLU(),nn.Linear(96,19))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015)
    OUT.mkdir(exist_ok=True)
    target=OUT/"defensive-rankings.npz"
    best=float("inf");history=[]
    for epoch in range(32):
        for idx in torch.randperm(len(x)).split(384):
            loss=-(labels[idx]*model(x[idx]).log_softmax(-1)).sum(-1).mean()
            optimizer.zero_grad();loss.backward();optimizer.step()
        with torch.no_grad():
            stats=evaluate(model(xv),tv);stats["epoch"]=epoch+1;history.append(stats)
            if stats["cross_entropy"]<best:
                best=stats["cross_entropy"]
                params=dict(fields=np.array(fields),mean=mean,scale=scale)
                for i,layer in enumerate(model[::2]):
                    params[f"w{i}"]=layer.weight.detach().numpy().T.copy()
                    params[f"b{i}"]=layer.bias.detach().numpy().copy()
                np.savez_compressed(target,**params)
    selected=min(history,key=lambda v:v["cross_entropy"])
    info=dict(path=str(target.relative_to(ROOT)),sha256=sha256(target.read_bytes()).hexdigest())
    save(OUT/"model.json",info)
    report=dict(training_positions=len(x),validation_positions=len(xv),training_seeds=split["training"],
                validation_seeds=split["validation"],usual=evaluate(prior,tv),selected=selected,history=history)
    save(OUT/"validation.json",report)
    print("Held-out defensive buttons",report["usual"],selected,flush=True)


if __name__=="__main__":
    train()
