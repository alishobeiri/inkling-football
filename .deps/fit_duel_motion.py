"""Learn differences between eight candidate first steps, using full-match splits."""
from hashlib import sha256

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from duel_forecast import forecast
from match_store import save
from sample_duel_motion import OUT,ROOT,split


def read(group,paths):
    xs,ys,usual=[],[],[]
    for p in paths:
        file=OUT/group/p.name.replace("match-","seed-").replace(".json",".npz")
        with np.load(file,allow_pickle=False) as a:
            if len(a["ticks"]):
                xs.append(a["x"])
                ys.append(a["y"])
                usual.append(a["baseline"])
    return np.concatenate(xs),np.concatenate(ys),np.concatenate(usual)


def objective(z,y):
    p=torch.cat((z[...,:2].sigmoid(),z[...,2:]),dim=-1)
    residual=(p-p.mean(1,keepdim=True))-(y-y.mean(1,keepdim=True))
    return F.binary_cross_entropy_with_logits(z[...,:2],y[...,:2])+F.smooth_l1_loss(z[...,2:],y[...,2:])+2*residual.square().mean()


def train(x,y,epochs,check=None):
    torch.manual_seed(82661)
    mean=x.mean((0,1))
    scale=x.std((0,1)).clip(.12)
    def transform(v):
        return torch.from_numpy(((v-mean)/scale).clip(-6,6))
    xt,yt=transform(x),torch.from_numpy(y)
    if check is not None:
        vx,vy=transform(check[0]),torch.from_numpy(check[1])
    net=nn.Sequential(nn.Linear(x.shape[-1],96),nn.ReLU(),nn.Linear(96,64),nn.ReLU(),nn.Linear(64,4))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.008)
    errors=[]
    for epoch in range(epochs):
        for ids in torch.randperm(len(xt)).split(56):
            loss=objective(net(xt[ids]),yt[ids])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),3.)
            optimizer.step()
        if check is not None:
            with torch.no_grad():
                errors.append(float(objective(net(vx),vy)))
    params=dict(mean=mean,scale=scale)
    for j,layer in enumerate(net[::2]):
        params[f"w{j}"]=layer.weight.detach().numpy().T.copy()
        params[f"b{j}"]=layer.bias.detach().numpy().copy()
    with torch.no_grad():
        v=net(xt[:3])
        v[...,:2]=v[...,:2].sigmoid()
        assert np.allclose(v.numpy(),forecast(x[:3],params),atol=1.e-5)
    return params,errors


def summarize(y):
    return dict(regain=float(y[:,0].mean()),threat=float(y[:,1].mean()),advanced_m=float(y[:,2].mean()*10),
                closest_m=float(y[:,3].mean()*5))


def paired_intervals(paths, chosen, uniform, usual):
    sizes=[]
    for path in paths:
        file=OUT/"calibrate"/path.name.replace("match-","seed-").replace(".json",".npz")
        with np.load(file,allow_pickle=False) as data:
            sizes.append(len(data["ticks"]))
    assert sum(sizes)==len(chosen)
    rng=np.random.default_rng(82662)
    draws=rng.integers(0,len(sizes),size=(3000,len(sizes)))
    totals=np.array(sizes)[draws].sum(1)
    intervals={}
    for other,reference in (("uniform",uniform),("usual",usual)):
        parts=np.split((chosen-reference)[:,:2],np.cumsum(sizes)[:-1])
        sums=np.array([p.sum(0) for p in parts])[draws].sum(1)
        for i,label in enumerate(("regain","threat")):
            rates=sums[totals>0,i]/totals[totals>0]
            intervals[label+"_minus_"+other]=np.quantile(rates,[.025,.975]).tolist()
    return intervals


def main():
    torch.set_num_threads(2)
    paths=split()
    choose=paths["fit"][::5]
    train_paths=[p for p in paths["fit"] if p not in choose]
    x,y,_=read("fit",train_paths)
    ex,ey,_=read("fit",choose)
    _,errors=train(x,y,36,check=(ex,ey))
    epochs=int(np.argmin(errors))+1
    x,y,_=read("fit",paths["fit"])
    model,_=train(x,y,epochs)
    cx,cy,usual=read("calibrate",paths["calibrate"])
    estimate=forecast(cx,model)
    dx=estimate-estimate.mean(1,keepdims=True)
    dy=cy-cy.mean(1,keepdims=True)
    correlations=[float(np.corrcoef(a.flatten(),b.flatten())[0,1]) for a,b in zip(dx.T,dy.T)]
    avg=cy.mean(1)
    # Each candidate was tried in each of the calibration positions, including positions with no natural regain.
    utility=estimate[...,0]-estimate[...,1]-.15*estimate[...,2]-.08*estimate[...,3]
    chosen=cy[np.arange(len(cy)),utility.argmax(1)]
    correct=((estimate[...,:2]-cy[...,:2])**2).mean((0,1))
    prior=((y[...,:2].mean((0,1))-cy[...,:2])**2).mean((0,1))
    usable=(correlations[0]>0 and correct[0]<prior[0] and chosen[:,0].mean()>avg[:,0].mean() and
            chosen[:,1].mean()<=avg[:,1].mean()+.02)
    target=OUT/"motion.npz"
    np.savez_compressed(target,**model)
    output=dict(fit_positions=len(y),calibration_positions=len(cy),epochs=epochs,usable=bool(usable),
                within_position_correlation=correlations,brier=correct.tolist(),fixed_prevalence_brier=prior.tolist(),
                selected=summarize(chosen),uniform=summarize(avg),usual=summarize(usual),
                paired_match_intervals_95=paired_intervals(paths["calibrate"],chosen,avg,usual),
                config=dict(path=str(target.relative_to(ROOT)),sha256=sha256(target.read_bytes()).hexdigest()))
    save(OUT/"calibration.json",output)
    print(output,flush=True)


if __name__=="__main__":
    main()
