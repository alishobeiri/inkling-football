"""Check how much offered direction adds beyond the same match geometry on unseen seeds."""
import json
import numpy as np
import torch
from torch import nn
from fit_turnover_action_value import DEST, fold, predict


def main():
    with np.load(DEST/"examples.npz") as z:
        seeds=z["seed"];x=z["x"];y=z["y"]
    test=np.isin(seeds,[s for s in set(seeds) if fold(s)==0])
    with np.load(DEST/"action-values.npz") as z:
        original=predict(dict(z),x[test])
    geom=x[:,:19]
    mu=geom[~test].mean(axis=0);sd=geom[~test].std(axis=0).clip(.1)
    X=torch.from_numpy(((geom-mu)/sd).clip(-5,5)); Y=torch.from_numpy(y)
    idx=torch.from_numpy(np.flatnonzero(~test));val=torch.from_numpy(np.flatnonzero(test))
    torch.manual_seed(15015);torch.set_num_threads(2)
    m=nn.Sequential(nn.Linear(X.shape[1],48),nn.Tanh(),nn.Linear(48,2))
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.02)
    best_loss=float('inf');best=None
    for epoch in range(12):
        for batch in idx[torch.randperm(len(idx))].split(256):
            opt.zero_grad();loss=nn.functional.binary_cross_entropy_with_logits(m(X[batch]),Y[batch]);loss.backward();opt.step()
        with torch.no_grad():
            pred=m(X[val])
            loss=nn.functional.binary_cross_entropy_with_logits(pred,Y[val]).item()
            if loss<best_loss:
                best_loss=loss;best=pred.sigmoid().numpy().copy()
    delta=(original-y[test])**2-(best-y[test])**2
    _,groups=np.unique(seeds[test],return_inverse=True)
    count=np.bincount(groups)
    sums=np.array([np.bincount(groups,weights=e) for e in delta.T]).T
    draws=np.random.default_rng(14976).integers(len(count),size=(1000,len(count)))
    boot=sums[draws].sum(axis=1)/count[draws].sum(axis=1)[:,None]
    report=dict(state_only_brier=np.mean((best-y[test])**2,axis=0).tolist(),
                with_direction_brier=np.mean((original-y[test])**2,axis=0).tolist(),
                change=np.mean(delta,axis=0).tolist(),change_95_seed_bootstrap=np.quantile(boot,[.025,.975],axis=0).tolist())
    (DEST/"direction-ablation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":main()
