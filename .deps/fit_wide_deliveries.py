"""Estimate who actually touches an inward delivery and the location/time of that touch."""
from concurrent.futures import ProcessPoolExecutor
from math import dist
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from bootstrap_support_role import wait
from compare_clean_defenses import frozen_json
from match_store import load_match,save
from play_crowded_warning import read
from qualify_inkling import ROOT,file_hash
from running_ball import UNCLAIMED,ball_at,encode,predictions
from shot_preparation import metres
from trace_wide_deliveries import OUT,groups
from wide_delivery import forecast,landing_features,release


def pack(job):
    group,path=job
    saved=read(OUT/group/path.name)
    if not saved:
        return []
    game=load_match(path);rows=game['decisions'];result=[]
    for e in saved:
        s=rows[e['tick']]['state']; f=release(rows,e['tick']); assert f and f['kicker']==e['kicker']
        k=f['kicker'] if f['kicker'] is not None else -20
        x,mask=encode(s,0,k);a=e['first']
        label=11*a['team']+a['shirt'] if a else UNCLAIMED
        assert mask[label]
        proj=tuple(q*54.4 for q in ball_at(s,8))
        nearest=min((dist(metres(pt),proj),index+n) for side,index in (('ours',0),('theirs',11))
                    for n,pt in enumerate(s[side]) if mask[index+n] and index+n!=11+k)[1]
        result.append((s,f,e,x,mask,label,a['time'] if a else 0,nearest))
    return result


def tensors(rows):
    return tuple(np.stack([r[j] for r in rows]) for j in (3,4,5,6))


def train(train_rows,valid_rows):
    import torch
    from torch import nn
    torch.manual_seed(690217);torch.set_num_threads(2)
    tx,mask,_,_=tensors(train_rows)
    mean=tx[mask].mean(0);scale=np.maximum(.08,tx[mask].std(0))
    def batch(rows):
        x,m,y,t=tensors(rows)
        return tuple(torch.from_numpy(v) for v in (np.clip((x-mean)/scale,-8,8),m,y,t.astype(np.float32)/10))
    x,m,y,t=batch(train_rows);validation=batch(valid_rows)
    net=nn.Sequential(nn.Linear(x.shape[-1],40),nn.ReLU(),nn.Linear(40,24),nn.ReLU(),nn.Linear(24,2))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0017)
    def loss(x,m,y,t):
        z=net(x);scores=z[...,0].masked_fill(~m,-1.e5)
        timing=nn.functional.smooth_l1_loss(z[torch.arange(len(x)),y,1],t,reduction='none')
        return nn.functional.cross_entropy(scores,y)+(timing*(y!=UNCLAIMED)).mean()
    best=float('inf');params={}
    for epoch in range(48):
        for idx in torch.randperm(len(x)).split(96):
            value=loss(x[idx],m[idx],y[idx],t[idx])
            optimizer.zero_grad();value.backward();optimizer.step()
        with torch.no_grad():
            current=float(loss(*validation))
        if current<best:
            best=current;params=dict(mean=mean,scale=scale,epoch=epoch,validation_loss=best)
            for j,layer in enumerate((net[0],net[2],net[4])):
                params['w'+str(j)]=layer.weight.detach().numpy().T.copy()
                params['b'+str(j)]=layer.bias.detach().numpy().copy()
    _,eta=predictions(tx,mask,params)
    xs=[];ys=[]
    for i,(s,_,e,_,_,k,_,_) in enumerate(train_rows):
        if k==UNCLAIMED:continue
        player=metres(s['ours' if k<11 else 'theirs'][k%11]);actual=e['first']['xy']
        xs.append(landing_features(s,k,float(eta[i,k])))
        ys.append((actual[0]-player[0],(actual[1]-player[1])*(1 if s['ball'][1]>=0 else -1)))
    z=np.asarray(xs);params['landing']=np.linalg.solve(z.T@z+8*np.eye(z.shape[1]),z.T@ys)
    return params


def report(rows,cfg):
    from statistics import median
    results=[]
    for s,f,e,_,_,label,t,nearest in rows:
        pred=forecast(s,f,cfg);top=pred['index'];visible=11<top<22 and pred['probability']>=cfg['confidence']
        results.append(dict(seed=e['seed'],tick=e['tick'],actual=label,guess=top,nearest=nearest,visible=visible,
              confidence=round(pred['probability'],5),corner=e['corner'],goal=e['against'],
              distance=dist(pred['target'],e['first']['xy']) if e['first'] and 'target' in pred else None,
              timing_error=abs(pred['eta']-t) if e['first'] and 'eta' in pred else None))
    def metrics(rs):
        errors=[r for r in rs if r['distance'] is not None]
        return dict(n=len(rs),exact=sum(r['actual']==r['guess'] for r in rs),
            nearest_at_eight_ticks=sum(r['actual']==r['nearest'] for r in rs),opponent_first=sum(11<=r['actual']<22 for r in rs),
            median_landing_error_m=median([r['distance'] for r in errors]) if errors else None,
            median_arrival_error_ticks=median([r['timing_error'] for r in errors]) if errors else None,
            goals_within_window=sum(r['goal'] for r in rs))
    return dict(all=metrics(results),confident_opponent=metrics([r for r in results if r['visible']]),
                corners=metrics([r for r in results if r['corner']]))


def main():
    wait(OUT/'touches.json');folders=groups()
    data={}
    for name,paths in folders.items():
        with ProcessPoolExecutor(3) as pool:
            data[name]=[r for rs in pool.map(pack,[(name,p) for p in paths],chunksize=2) for r in rs]
    path=OUT/'first-contact.npz'
    if not path.exists():
        params=train(data['train'],data['validation'])
        with NamedTemporaryFile(dir=OUT,suffix='.npz',delete=False) as temp:
            temp_path=Path(temp.name)
            try:
                np.savez(temp,**params);temp.close()
                os.replace(temp_path,path)
            finally:
                temp_path.unlink(missing_ok=True)
    cfg=dict(path=str(path.relative_to(ROOT)),sha256=file_hash(path),confidence=.55)
    frozen_json(OUT/'forecast.json',cfg)
    report_data={name:report(rs,cfg) for name,rs in data.items()}
    save(OUT/'forecast-performance.json',report_data)
    print(report_data,flush=True)


if __name__=='__main__':
    main()
