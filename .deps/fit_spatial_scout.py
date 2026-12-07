"""Fit a shared player encoder and learn which opponents and teammates matter to the next action."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_store import save
from spatial_scout import rank

OUT=ROOT/"runs/tinker-imitation/spatial-scout"


def load(seeds):
    records=[]
    for s in seeds:
        with np.load(OUT/f"seed-{s}.npz") as a:
            records.append([a[k] for k in ("p","m","x","u","y","defending")])
    return [torch.from_numpy(np.concatenate(column)) for column in zip(*records)]


class PlayerRank(nn.Module):
    def __init__(self,field_size):
        super().__init__()
        self.player=nn.Sequential(nn.Linear(23,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU())
        self.attention=nn.Linear(32,3)
        self.output=nn.Sequential(nn.Linear(field_size+256,144),nn.ReLU(),nn.Linear(144,96),nn.ReLU(),nn.Linear(96,19))
        nn.init.zeros_(self.output[-1].weight);nn.init.zeros_(self.output[-1].bias)

    def forward(self,p,m,x,u):
        h=self.player(p)
        weight=self.attention(h).masked_fill(~m[...,None],-1e5).softmax(dim=-2)
        pool=(weight.transpose(-1,-2)@h).flatten(1)
        maximum=h.masked_fill(~m[...,None],-1e5).max(dim=-2).values.flatten(1)
        return u+self.output(torch.cat((x,pool,maximum),dim=-1))


def fit():
    design=json.loads((OUT/"design.json").read_text())
    seeds=design["train"]+design["tune"]+design["test"]
    deadline=time.monotonic()+7200
    while not all((OUT/f"seed-{s}.npz").is_file() for s in seeds):
        if time.monotonic()>deadline:raise TimeoutError("Training observations incomplete")
        time.sleep(3)
    torch.manual_seed(8661);torch.set_num_threads(3)
    train,tune,test=(load(design[s]) for s in ("train","tune","test"))
    mean=train[2].float().mean(0);scale=train[2].float().std(0,unbiased=False).clamp(min=.05)
    def get(data,ix):
        return (data[0][ix].float(),data[1][ix],((data[2][ix].float()-mean)/scale).clamp(-8,8),
                data[3][ix].float(),data[4][ix].long())
    model=PlayerRank(len(mean))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.015)
    def evaluate(data):
        with torch.no_grad():
            output=[]
            for ix in torch.arange(len(data[4])).split(512):
                p,m,x,u,y=get(data,ix);output.append(model(p,m,x,u))
            v=torch.cat(output);y=data[4].long()
            return dict(cross_entropy=nn.functional.cross_entropy(v,y).item(),
                        accuracy=(v.argmax(-1)==y).float().mean().item(),
                        defense_accuracy=(v.argmax(-1)[data[5]]==y[data[5]]).float().mean().item())
    best=float("inf");target=OUT/"players.npz";epochs=[]
    for epoch in range(12):
        for ix in torch.randperm(len(train[4])).split(384):
            p,m,x,u,y=get(train,ix);v=model(p,m,x,u)
            loss=nn.functional.cross_entropy(v,y)+.006*(v-u).square().mean()
            opt.zero_grad();loss.backward();opt.step()
        metrics=evaluate(tune);epochs.append(metrics)
        if metrics["cross_entropy"]<best:
            best=metrics["cross_entropy"]
            params=dict(mean=mean.numpy(),scale=scale.numpy())
            for k,layer in (("player0",model.player[0]),("player1",model.player[2]),("attention",model.attention),
                            ("out0",model.output[0]),("out1",model.output[2]),("out2",model.output[4])):
                params["w_"+k]=layer.weight.detach().numpy().T.copy()
                params["b_"+k]=layer.bias.detach().numpy().copy()
            with torch.no_grad():
                p,m,x,u,y=get(tune,slice(0,32))
                v=rank(p.numpy(),m.numpy(),tune[2][:32].float().numpy(),u.numpy(),params)
                assert np.allclose(v,model(p,m,x,u).numpy(),atol=.0001)
            np.savez_compressed(target,**params)
        print("Epoch",epoch+1,"validation",metrics,flush=True)
    p,m,x,u,y,defense=[t.numpy() for t in test]
    with np.load(target) as model_data:
        res=np.concatenate([rank(p[i:i+384].astype(np.float32),m[i:i+384],x[i:i+384].astype(np.float32),
                              u[i:i+384].astype(np.float32),model_data) for i in range(0,len(y),384)])
    def measure(mask):
        return dict(decisions=int(mask.sum()),prior=float(np.mean(u[mask].argmax(-1)==y[mask])),
                    spatial=float(np.mean(res[mask].argmax(-1)==y[mask])),
                    prior_top2=float(np.mean((np.argsort(-u[mask])[:,:2]==y[mask,None]).any(1))),
                    spatial_top2=float(np.mean((np.argsort(-res[mask])[:,:2]==y[mask,None]).any(1))))
    audit=dict(training=len(train[4]),tuning=len(tune[4]),held_out=measure(np.ones(len(y),bool)),
               defense=measure(defense),epochs=epochs)
    save(OUT/"held-out.json",audit)
    save(OUT/"model.json",dict(path=str(target.relative_to(ROOT)),sha256=sha256(target.read_bytes()).hexdigest()))
    print("Held out",audit["held_out"],audit["defense"],flush=True)


if __name__=="__main__":fit()
