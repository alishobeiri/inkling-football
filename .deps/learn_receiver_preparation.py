"""Fit the next receiver and the danger conditional on that receipt as separate outcomes."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import sleep

import numpy as np

from compare_clean_defenses import frozen_json
from fit_incoming_receiver import sources
from learn_exposed_pass_receiver import OUT as OLD, evaluate, extract, predictions
from match_store import load_match,save
from play_crowded_warning import read
from qualify_first_defender_at_loss import OUT as DEFENSE
from qualify_inkling import file_hash
from receiver_preparation import NONE, forecasts, inputs
from replay_mark_before_or_after_release import GROUPS

OUT=OLD/'passer-preparation'


def encode_file(job):
    group,path,prior=job
    root=OLD/group
    if group=='new_matches':
        root.mkdir(exist_ok=True)
        records=extract((group,path,prior))
    else:
        records=read(root/path.name.replace('match-','seed-'))
    rows=load_match(path)['decisions']
    encoded=[]
    for r in records:
        x,mask=inputs(rows,r['tick'],r['candidates'])
        target=r['receiver'] if r['receiver']>=0 and mask[r['receiver']] else NONE
        meta=[r[k] for k in ('seed','tick','spell','receiver','age','exposed')]
        encoded.append((x,mask,target,int(r['exposed']),meta))
    return encoded


def dataset(name,paths,prior):
    dest=OUT/(name+'.npz')
    if not dest.exists():
        with ProcessPoolExecutor(3) as pool:
            rows=[r for part in pool.map(encode_file,[(name,p,prior) for p in paths]) for r in part]
        x,m,y,o,meta=zip(*rows)
        tmp=dest.with_suffix('.pending.npz')
        np.savez_compressed(tmp,x=np.stack(x),mask=np.stack(m),next=np.array(y),exposed=np.array(o),meta=np.array(meta))
        tmp.replace(dest)
    with np.load(dest,allow_pickle=False) as a:
        return {k:a[k] for k in a}


def fit(train,tune):
    import torch
    from torch import nn
    from torch.nn import functional as fn
    torch.manual_seed(725183)
    torch.set_num_threads(2)
    present=train['x'][train['mask']]
    mean,scale=present.mean(0),np.maximum(.08,present.std(0))
    def tensors(batch):
        x=torch.from_numpy(np.clip((batch['x']-mean)/scale,-6,6))
        return x,torch.from_numpy(batch['mask']),torch.from_numpy(batch['next']),torch.from_numpy(batch['exposed']).float()
    xt,mt,yt,ot=tensors(train); xv,mv,yv,ov=tensors(tune)
    net=nn.Sequential(nn.Linear(xt.shape[-1],56),nn.ReLU(),nn.Linear(56,32),nn.ReLU(),nn.Linear(32,2))
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    best=float('inf')
    for epoch in range(20):
        for idx in torch.randperm(len(xt)).split(256):
            out=net(xt[idx])
            y=yt[idx]
            logits=out[:,:,0].masked_fill(~mt[idx],-1e8)
            loss=fn.cross_entropy(logits,y)
            eligible=y!=NONE
            if eligible.any():
                at=torch.arange(len(idx))[eligible]
                loss=loss+.65*fn.binary_cross_entropy_with_logits(out[at,y[eligible],1],ot[idx][eligible])
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            z=net(xv)
            p=torch.softmax(z[:,:,0].masked_fill(~mv,-1e8),1)
            joint=p*torch.sigmoid(z[:,:,1])
            joint[:,NONE]=0
            truth=torch.where((yv!=NONE)&(ov>0),joint[torch.arange(len(yv)),yv],1-joint.sum(1))
            objective=-torch.log(truth.clamp_min(1e-7)).mean().item()
            if objective<best:
                best=objective
                model=dict(mean=mean,scale=scale,epoch=np.array(epoch+1))
                for j,layer in enumerate(net[::2]):
                    model[f'w{j}']=layer.weight.numpy().T.copy()
                    model[f'b{j}']=layer.bias.numpy().copy()
                a,b=forecasts(tune['x'][:64],tune['mask'][:64],model)
                assert np.allclose(b,joint[:64].numpy(),atol=.0001) and np.allclose(a,p[:64].numpy(),atol=.0001)
    dest=OUT/'preparation.npz'
    tmp=dest.with_suffix('.pending.npz')
    np.savez_compressed(tmp,**model);tmp.replace(dest)
    return model


def score(data,model):
    _,risk=forecasts(data['x'],data['mask'],model)
    shirts=risk.argmax(1)
    result=[]
    for (seed,t,spell,receiver,age,exposed),j,p in zip(data['meta'],shirts,risk.max(1)):
        r=dict(seed=int(seed),tick=int(t),spell=int(spell),receiver=int(receiver),age=int(age),exposed=bool(exposed))
        result.append((r,float(p),int(j)))
    return result


def main():
    OUT.mkdir(exist_ok=True)
    plan=read(OLD/'design.json')
    groups=sources()
    for name,study,stage in GROUPS:
        label={'development':'current_first','replication':'current_repeat','prospective':'current_prospective'}[name]
        groups[label]=sorted(study.glob(f'{stage}-*/current/match-*.json'))
        assert {p.name for p in groups[label]}==set(plan['seeds'][label])
    reserved=sum(read(DEFENSE/'design.json')['confirmation'],[])
    assert not ({f'match-{s}.json' for s in reserved}&{p.name for ps in groups.values() for p in ps})
    frozen_json(OUT/'design.json',dict(original=plan['seeds'],prospective=reserved,method=(
        'On the same historical training examples, predict the next teammate to receive or no eligible '
        'receiver, then whether that receiver will be exposed centrally. Use only pre-action geometry and '
        '0.3 s of visible passer, ball and receiver motion plus current possession age. Fit on the old '
        '160, select the epoch by joint-event log loss and threshold by unique-receipt F0.5 on the old '
        'eighty. Recheck the previous held results, then evaluate once on forty additional finished hard '
        'fixtures which have never entered this forecast comparison. These are observational predictions.')))
    data=dataset('train',groups['train'],plan['prior'])
    tune=dataset('tune',groups['tune'],plan['prior'])
    model_file=OUT/'preparation.npz'
    if model_file.exists():
        with np.load(model_file,allow_pickle=False) as a:model=dict(a)
    else:
        model=fit(data,tune)
    proposals=score(tune,model)
    grid=np.quantile([p for _,p,_ in proposals],np.linspace(.05,.995,31))
    evaluated=[(evaluate(proposals,float(c)),float(c)) for c in grid]
    cut=max((v['f_half'],v['precision'],c) for v,c in evaluated if v['alarms']>=15)[2]
    frozen_json(OUT/'model.json',dict(sha256=file_hash(model_file),threshold=cut,epoch=int(model['epoch'])))
    report={}
    for name in ('tune','held','current_first','current_repeat','current_prospective','new_matches'):
        if name=='new_matches':
            for j,block in enumerate(read(DEFENSE/'design.json')['confirmation'],1):
                folder=DEFENSE/f'confirmation-{j}'/'current'
                while not (folder/'verified-decisions.json').exists():
                    sleep(10)
                assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==block
            groups[name]=sorted(DEFENSE.glob('confirmation-*/current/match-*.json'))
            assert len(groups[name])==40
        current=tune if name=='tune' else dataset(name,groups[name],plan['prior'])
        report[name]=evaluate(score(current,model),cut)
        if name=='new_matches':
            base=read(OLD/'model.json')
            rs=[r for p in sorted((OLD/name).glob('seed-*.json')) for r in read(p)]
            report[name]['earlier_model']=evaluate(predictions(rs,base['head'],'risk'),base['threshold'])
        save(OUT/'results.json',report)
        print(name,report[name],flush=True)


if __name__=='__main__':
    main()
