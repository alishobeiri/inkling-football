"""Rank counterfactual first buttons using only physical evidence available before the action."""
from collections import Counter
from math import exp
import json,sys
import numpy as np
from compare_clean_defenses import frozen_json
from match_store import save
from offside_attempt import log_odds
from probe_regain_balance import OUT,ARMS

WEIGHTS={'gf':4,'ga':-6,'kept_two':.65,'advanced':.45,'completed':.20}
METRICS=tuple(WEIGHTS)
def get(stage):
    ds=[r for p in sorted((OUT/stage).glob('seed-*.json')) for r in json.loads(p.read_text())['records']]
    assert len(ds)==json.loads((OUT/(stage+'.json')).read_text())['positions']
    probs=json.loads((OUT/'forecasts/predictor.json').read_text());assert probs['passed']
    vectors={(r['seed'],r['tick']):r['x'] for r in json.loads((OUT/'forecasts'/(stage+'-positions.json')).read_text())}
    for r in ds:
        f=r['situation'];x=vectors[r['seed'],r['tick']]
        r['x']=[f['depth'],f['width'],f['gap'],f['speed'],min(10,f['loose_ticks']),int(f['goalward']),int(f['back_to_play']),1/(1+exp(-log_odds(x,probs['model'])))]
    return ds

def utility(z):
    return sum(z[k]*v for k,v in WEIGHTS.items())
def model(rows,penalty):
    x=np.array([r['x'] for r in rows]);mean=x.mean(0);sd=x.std(0).clip(.04)
    x=np.c_[np.ones(len(x)),np.clip((x-mean)/sd,-3,3)]
    y=np.array([[utility(r['outcomes'][a])-utility(r['outcomes']['usual']) for a in ARMS[1:]] for r in rows])
    w=np.linalg.solve(x.T@x+penalty*np.eye(x.shape[1]),x.T@y)
    return dict(mean=mean.tolist(),sd=sd.tolist(),w=w.tolist())

def preferred(r,m,threshold):
    x=np.r_[1,np.clip((np.array(r['x'])-m['mean'])/m['sd'],-3,3)]
    z=x@np.array(m['w'])
    for j in np.argsort(-z):
        a=ARMS[j+1];f=r['situation'];k=r['outcomes'][a]['button']
        if z[j]<threshold:return 'usual'
        if k==r['outcomes']['usual']['button'] or (k=='x' and not f['facing']):continue
        # The archive does not log sprint availability in the branch descriptor.
        if k=='R':continue
        return a
    return 'usual'

def stats(rows,selected):
    changed=Counter();old=Counter();new=Counter()
    for r,a in zip(rows,selected,strict=True):
        for k in METRICS:
            old[k]+=r['outcomes']['usual'][k];new[k]+=r['outcomes'][a][k]
        if a!='usual':changed[a]+=1
    d={k:new[k]-old[k] for k in METRICS}
    good=sum(changed.values())>=12 and d['ga']<=0 and d['gf']>=0 and d['kept_two']>=0 and d['advanced']>=0 and (d['ga']<0 or d['kept_two']>=3)
    return dict(usual=old,alternative=new,changes=changed,delta=d,passed=good)
def main(stage):
    frozen_json(OUT/'ranking-design.json',dict(utility=WEIGHTS,penalties=[8,32,96],thresholds=[.12,.30,.55],
        method="Use matched within-position utility changes for six first actions. Fit ridge regression on match-grouped folds of development, treating unchanged actions as zero improvement. Fit eight physical predictors including the separately trained chance that this is a secure recovery. Choose a held-out-fold threshold and penalty with at least twelve changed decisions, no extra goals against or fewer goals for, no fewer secured or advancing possessions, and fewer goals against or three extra secured possessions. Rank by goals prevented, goals scored, secured and advancing possessions. Apply the same frozen policy to confirmation."))
    if stage=='design':return
    rs=get(stage)
    if stage=='development':
        cases=[]
        for penalty in (8,32,96):
            ms={i:model([r for r in rs if r['seed']%5!=i],penalty) for i in range(5)}
            for th in (.12,.30,.55):
                cases.append(dict(penalty=penalty,threshold=th,**stats(rs,[preferred(r,ms[r['seed']%5],th) for r in rs])))
        rank=lambda c:(-c['delta']['ga'],c['delta']['gf'],c['delta']['kept_two'],c['delta']['advanced'])
        best=max((c for c in cases if c['passed']),key=rank,default=None)
        save(OUT/'ranking-development.json',dict(selected=best,trials=cases,model=model(rs,best['penalty']) if best else None))
        print(best,flush=True)
    else:
        source=json.loads((OUT/'ranking-development.json').read_text());b=source['selected']
        if b is None:return
        sc=stats(rs,[preferred(r,source['model'],b['threshold']) for r in rs]);save(OUT/'ranking-confirmation.json',sc);print(sc,flush=True)
if __name__=='__main__':main(sys.argv[1])
