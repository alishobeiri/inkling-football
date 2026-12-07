"""Distill soft expert preferences on hard Inkling trajectories, with by-game evaluation."""
from concurrent.futures import ProcessPoolExecutor
from os import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from audit_contested_first_touches import PARENT
from bootstrap_support_role import wait
from collect_hard_context_examples import OUT,folders
from compare_clean_defenses import frozen_json
from demonstration_scout import weights
from hard_demonstration_read import encode,predict
from match_store import load_match,save
from mirrored_scout import REMAP
from play_crowded_warning import read
from player_context import ACTION_KEYS
from qualify_inkling import ROOT,file_hash

SPATIAL=ROOT/'runs/tinker-imitation/spatial-scout/model.json'


def pack(job):
    group,path=job
    src=OUT/group/(path.stem+'.npz')
    wait(src)
    with np.load(src) as label:
        ticks,logits=label['ticks'],label['logits'].astype(np.float32)
    g=load_match(path);rs=g['decisions'];f=g['features']['demonstration_scout'];sp=read(SPATIAL)
    prior=weights(f['path'],f['sha256']);spatial=weights(sp['path'],sp['sha256'])
    result=[]
    for tick,teacher in zip(ticks,logits,strict=True):
        t=int(tick);s=rs[t]['state']
        x,base,flipped=encode(s,rs[max(0,t-4):t],prior,spatial)
        if flipped:teacher=teacher[REMAP]
        k=rs[t]['reply']
        usual=ACTION_KEYS.index(k) if k in ACTION_KEYS else -1
        if flipped and usual>=0:usual=int(REMAP[usual])
        result.append((x,base,teacher,usual,s['possession'][0],s['ball'][0],g['seed']))
    return result


def audit(rows,logits):
    teacher=np.stack([r[2] for r in rows]);truth=teacher.argmax(axis=1)
    base=np.stack([r[1] for r in rows]).argmax(axis=1)
    usual=np.array([r[3] for r in rows])
    best=logits.argmax(axis=1)
    margin=np.sort(logits,axis=1)[:,-1]-np.sort(logits,axis=1)[:,-2]
    def metrics(mask):
        return dict(cases=int(mask.sum()),expert_matches_inkling=int(((truth==usual)&mask).sum()),
            expert_matches_spatial=int(((truth==base)&mask).sum()),
            expert_matches_hard_estimate=int(((truth==best)&mask).sum()),
            hard_estimate_inside_expert_top_two=int((np.any(np.argsort(-teacher)[:,:2]==best[:,None],axis=1)&mask).sum()))
    groups={'all':np.ones(len(rows),dtype=bool),'defending':np.array([r[4]==1 for r in rows]),
        'loose':np.array([r[4]==-1 for r in rows]),'attacking':np.array([r[4]==0 for r in rows])}
    for n in (.5,1.,2.):
        groups['disagrees_margin_'+str(n)]=(usual>=0)&(best!=usual)&(margin>=n)
    return {name:metrics(mask) for name,mask in groups.items()}


def main():
    import torch
    from torch import nn
    torch.set_num_threads(2);torch.manual_seed(291731)
    pieces=folders()
    sets={}
    for g,paths in pieces.items():
        with ProcessPoolExecutor(2) as pool:
            sets[g]=[r for batch in pool.map(pack,[(g,p) for p in paths]) for r in batch]
    train=sets['train']
    x,base,teach=[np.stack([r[k] for r in train]) for k in range(3)]
    mean=x.mean(0);scale=np.maximum(.05,x.std(0))
    def batch(rows):
        a,b,t=[np.stack([r[k] for r in rows]) for k in range(3)]
        return (torch.from_numpy(np.clip((a-mean)/scale,-7,7)),torch.from_numpy(b),torch.from_numpy(t))
    x,base,teach=batch(train)
    v,_b,vt=batch(sets['tune'])
    net=nn.Sequential(nn.Linear(x.shape[1],128),nn.ReLU(),nn.Linear(128,80),nn.ReLU(),nn.Linear(80,19))
    nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
    prior_weight=nn.Parameter(torch.tensor(.7))
    optimizer=torch.optim.AdamW([*net.parameters(),prior_weight],lr=.001,weight_decay=.012)
    def loss(output,target):
        return .55*nn.functional.cross_entropy(output,target.argmax(-1))+.45*nn.functional.cross_entropy(output/1.7,(target/1.7).softmax(-1))*1.7
    best=float('inf');params={}
    for epoch in range(30):
        for ix in torch.randperm(len(x)).split(192):
            correction=net(x[ix]);pred=prior_weight*base[ix]+correction
            val=loss(pred,teach[ix])+.001*correction.square().mean()
            optimizer.zero_grad();val.backward();optimizer.step()
        with torch.no_grad():
            valid=float(loss(prior_weight*_b+net(v),vt))
        if valid<best:
            best=valid
            params=dict(mean=mean,scale=scale,prior_weight=float(prior_weight.detach()),epoch=epoch)
            for j,layer in enumerate((net[0],net[2],net[4])):
                params['w'+str(j)]=layer.weight.detach().numpy().T.copy()
                params['b'+str(j)]=layer.bias.detach().numpy().copy()
            expected=(prior_weight*_b[:20]+net(v[:20])).detach().numpy()
            original=np.stack([r[0] for r in sets['tune'][:20]])
            assert np.allclose(expected,predict(original,_b[:20].numpy(),params),atol=2e-5)
    model=OUT/'hard-prior.npz'
    if not model.exists():
        with NamedTemporaryFile('wb',dir=OUT,delete=False) as f:np.savez_compressed(f,**params)
        replace(f.name,model)
    with np.load(model,allow_pickle=False) as stored:
        assert all(np.allclose(v,stored[k]) for k,v in params.items())
    audit_out={}
    for g,rs in sets.items():
        preds=predict(np.stack([r[0] for r in rs]),np.stack([r[1] for r in rs]),params)
        audit_out[g]=audit(rs,preds)
    frozen_json(OUT/'model.json',dict(path=str(model.relative_to(ROOT)),sha256=file_hash(model),spatial=read(SPATIAL)))
    save(OUT/'held-action-rankings.json',dict(epoch=params['epoch'],results=audit_out))
    print('Held-out hard reference agreement',audit_out['test'],flush=True)


if __name__=='__main__':main()
