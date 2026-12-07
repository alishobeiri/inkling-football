"""Learn the native button and the distinct effect it produces, using matched supervision."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from collect_effective_play import OUT
from effective_play import effect_prior
from match_store import save
from recent_play import logits
from train_recent_play import prior,save_net


def load(seeds,sources):
    columns=[]
    for s in seeds:
        for src in sources:
            p=OUT/src/f"seed-{s}.npz"
            deadline=time.monotonic()+3600
            while not p.exists():
                if time.monotonic()>deadline:raise TimeoutError(p)
                time.sleep(2)
            with np.load(p) as a:columns.append(tuple(a[k] for k in ("x","hold","native","y")))
    return tuple(np.concatenate(c) for c in zip(*columns))


def batch(data,net):
    x,mask,native,y=data
    p=logits(x[:,:len(net["mean"])],net);e=effect_prior(p,mask)
    eff=np.where(mask,0.,native);eff[:,0]=np.where(mask,native,0.).sum(1)
    assert np.allclose(eff.sum(1),1.,atol=2e-5)
    y_eff=np.where(mask[np.arange(len(y)),y],0,y);m=mask.copy();m[:,0]=False
    return [torch.from_numpy(v) for v in (x,p,e,native,eff,m,y.astype(np.int64),y_eff.astype(np.int64))]


def evaluate(native,effect,data):
    x,prior,pe,target,e,masked,y,ye=data
    pred=native.argmax(1)
    pred_effect=effect.masked_fill(masked,-1e9).argmax(1)
    n=len(y);in_box=(x[:,1]>0)&(x[:,15]<-32)
    # Field positions, not rankings or future labels, select the attacking and defending subsets.
    is_pass=(y>=9)&(y<=11)
    pass_pred=(pred>=9)&(pred<=11)
    return dict(ticks=n,native_accuracy=float((pred==y).float().mean()),
        effect_accuracy=float((pred_effect==ye).float().mean()),hold_precision=float(((pred_effect==0)&(ye==0)).sum()/max(1,int((pred_effect==0).sum()))),
        hold_recall=float(((pred_effect==0)&(ye==0)).sum()/max(1,int((ye==0).sum()))),
        defenses=int(in_box.sum()),defensive_effect_accuracy=float((pred_effect[in_box]==ye[in_box]).float().mean()),
        passes=int(is_pass.sum()),predicted_passes=int(pass_pred.sum()),
        pass_precision=float((pass_pred&is_pass).sum()/max(1,int(pass_pred.sum()))),
        pass_recall=float((pass_pred&is_pass).sum()/max(1,int(is_pass.sum()))),
        short_passes=int((y==11).sum()),predicted_short_passes=int((pred==11).sum()),
        effect_nll=float(F.cross_entropy(effect.masked_fill(masked,-1e9),ye)))


def fit():
    torch.manual_seed(1324);torch.set_num_threads(2);base=prior()
    design=json.loads((OUT/"learning-design.json").read_text())
    assert "ball upfield from centre"==base["fields"][15]
    train,tune,test=[batch(load(design[k],design["sources"]),base) for k in ("train","tune","test")]
    mean=train[0].mean(0);scale=train[0].std(0,unbiased=False).clamp(min=.05)
    norm=lambda x:((x-mean)/scale).clamp(-8,8)
    xt,xv=norm(train[0]),norm(tune[0])
    model=nn.Sequential(nn.Linear(xt.shape[1],192),nn.ReLU(),nn.Linear(192,160),nn.ReLU(),
                        nn.Linear(160,96),nn.ReLU(),nn.Linear(96,38))
    nn.init.zeros_(model[-1].weight);nn.init.zeros_(model[-1].bias)
    opt=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.012)
    best=float("inf");path=OUT/"controls.npz";epochs=[]
    def loss_for(d,u,e,qn,qe,invalid):
        du,de=d.chunk(2,dim=1)
        sn=(u+du).log_softmax(1)
        se=(e+de).masked_fill(invalid,-1e9).log_softmax(1)
        ce=-(qn*sn).sum(1).mean()-(qe*se).sum(1).mean()
        return .5*ce+.002*d.square().mean()
    for epoch in range(22):
        for ix in torch.randperm(len(xt)).split(768):
            d=model(xt[ix]);loss=loss_for(d,*[t[ix] for t in train[1:6]])
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            d=model(xv);value=float(loss_for(d,*tune[1:6]));epochs.append(value)
            if value<best:
                best=value;params=save_net(path,model,mean.numpy(),scale.numpy())
                np.testing.assert_allclose(d[:48].numpy(),logits(tune[0][:48].numpy(),params),atol=2e-5)
    cfg=dict(path=str(path.relative_to(ROOT)),sha256=sha256(path.read_bytes()).hexdigest())
    save(OUT/"model.json",cfg)
    with np.load(path) as params:
        d=torch.from_numpy(logits(test[0].numpy(),params))
    native,e=d.chunk(2,dim=1)
    usual=evaluate(test[1],test[2],test)
    # Compare class collapse after ordinary training with explicitly learning the effect.
    n=test[1]+native
    hold=test[5].clone();hold[:,0]=True
    summed=torch.from_numpy(effect_prior(n.numpy(),hold.numpy()))
    only=evaluate(n,summed,test);trained=evaluate(n,test[2]+e,test)
    result=dict(training=len(xt),validation=len(xv),held_out_seeds=design["test"],best_epoch=1+int(np.argmin(epochs)),
        prior=usual,native_head=only,effect_head=trained,validation_loss=epochs)
    save(OUT/"held-out.json",result);print(json.dumps({k:result[k] for k in ("prior","native_head","effect_head")}),flush=True)


if __name__=="__main__":fit()
