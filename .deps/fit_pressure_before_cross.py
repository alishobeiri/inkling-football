"""Estimate paired press values on older hard fixtures, then score the frozen rule on newer games."""
from concurrent.futures import ProcessPoolExecutor
from os import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from audit_contested_first_touches import sources
from bootstrap_support_role import wait
from compare_clean_defenses import frozen_json
from match_store import load_match, save
from play_crowded_warning import read
from probe_pressure_before_cross import OUT
from qualify_inkling import ROOT,file_hash
from trace_wide_deliveries import groups as historical
from wing_press_value import ARMS,METRICS,VALUE,alternative,estimate,features


def pack(job):
    group,path=job
    dest=OUT/group/path.name
    wait(dest)
    batch=read(dest)
    if not batch:
        return []
    game=load_match(path)
    result=[]
    for record in batch:
        row=game['decisions'][record['tick']]
        x=features(row['state'],record['info'],row['reply'])
        outcomes=[[int(a['regain'] is not None),int(a['shot']),int(a['delivered']),a['ga'],a['gf']]
                  for a in (record['arms'][arm] for arm in ARMS)]
        result.append((x,outcomes,record['seed'],record['tick']))
    return result


def get(paths,name):
    with ProcessPoolExecutor(3) as pool:
        rows=[r for batch in pool.map(pack,[(name,p) for p in paths]) for r in batch]
    return np.stack([r[0] for r in rows]),np.asarray([r[1] for r in rows],dtype=np.float32),[(r[2],r[3]) for r in rows]


def evaluate(model,group,k,cut):
    x,outcomes,_=group
    choices=np.array([alternative(estimate(v,model,k),cut) or 0 for v in x],dtype=int)
    selected=outcomes[np.arange(len(x)),choices]
    base=outcomes[:,0,:]
    totals=lambda ys: {m:int(v) for m,v in zip(METRICS,ys.sum(axis=0),strict=True)}
    return dict(cases=len(x),personal=int((choices==1).sum()),teammate=int((choices==2).sum()),
        original=totals(base),selected=totals(selected),gain_per_opportunity=float(np.mean((selected-base)@VALUE)))


def main():
    old=historical()
    current=sources()
    sets=[set(p.name for p in ps) for ps in (old['train'],old['validation'],*current.values())]
    assert len(set.union(*sets))==sum(map(len,sets))
    frozen_json(OUT/'value-design.json',dict(
        folds=['240 archived hard games for neighbors, 80 different historical games for selecting bandwidth and minimum advantage, then 3 x 40 recent hard games for transfer'],
        metrics=list(METRICS),weights=VALUE.tolist(),neighborhoods=[48,96,160],gains=[.04,.12,.22],
        selection='Freeze the neighborhood and minimum advantage with the highest paired five-second utility on historical validation, requiring at least 25 intervention opportunities. Include all other positions as ordinary. Transfer test reports all outcomes on each unseen cohort. Match adoption depends only on full paired hard results.'))
    x,y,_=get(old['train'],'train')
    model=dict(x=x,scale=np.maximum(x.std(axis=0),[1.8,1.8,2.2,1.5,3,4,.1,.2]),outcomes=y,prior=y.mean(axis=0))
    model_path=OUT/'press-outcomes.npz'
    if not model_path.exists():
        with NamedTemporaryFile('wb',dir=OUT,delete=False) as dest:
            np.savez_compressed(dest,**model)
        replace(dest.name,model_path)
    with np.load(model_path,allow_pickle=False) as stored:
        assert all(np.array_equal(v,stored[k]) for k,v in model.items())
    validation=get(old['validation'],'validation')
    contenders=[]
    for k in (48,96,160):
        for cut in (.04,.12,.22):
            result=evaluate(model,validation,k,cut)
            contenders.append(dict(neighbors=k,min_gain=cut,**result))
    eligible=[v for v in contenders if v['personal']+v['teammate']>=25]
    chosen=max(eligible,key=lambda v:(v['gain_per_opportunity'],v['min_gain'],v['neighbors']))
    cfg=dict(neighbors=chosen['neighbors'],min_gain=chosen['min_gain'],path=str(model_path.relative_to(ROOT)),sha256=file_hash(model_path))
    frozen_json(OUT/'model.json',cfg)
    save(OUT/'validation-comparisons.json',dict(training_cases=len(y),validation_cases=len(validation[0]),grid=contenders,selected=chosen))
    print('historical validation',chosen,flush=True)
    results={}
    for name,paths in current.items():
        group=get(paths,name)
        results[name]=evaluate(model,group,cfg['neighbors'],cfg['min_gain'])
    pooled={arm:{m:sum(v[arm][m] for v in results.values()) for m in METRICS} for arm in ('original','selected')}
    save(OUT/'transfer.json',dict(cohorts=results,pooled=pooled))
    print('transfer',pooled,flush=True)


if __name__=='__main__':
    main()
