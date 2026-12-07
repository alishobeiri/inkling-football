"""Check whether predecision outlet-risk estimates also distinguish future goals."""
from concurrent.futures import ProcessPoolExecutor
from math import exp
from statistics import mean
from time import sleep

import numpy as np

from bootstrap_support_role import wait
from compare_clean_defenses import frozen_json
from first_touch_danger import log_odds
from learn_settled_outlet_risk import OUT, PASS, vector
from match_store import load_match, save
from play_crowded_warning import read


def probability(row,model):
    z=log_odds(vector(row,model['geometry']),model['heads']['settled_home_loss'])
    return 1/(1+exp(-max(-30,min(30,z))))


def score_game(job):
    group,path,model,cuts=job
    game=load_match(path)
    states=[r['state'] for r in game['decisions']]+[game['final_state']]
    result=[]
    for r in read(OUT/group/path.name):
        t=r['tick']
        prob=probability(r,model)
        band='low' if prob<=cuts[0] else 'high' if prob>=cuts[1] else 'middle'
        for ticks in (100,300):
            if t+ticks>=len(states):
                continue
            gf,ga=[new-old for new,old in zip(states[t+ticks]['score'],states[t]['score'],strict=True)]
            result.append((ticks,band,int(gf>0),int(ga>0),game['seed']))
    return result


def summarize(rows):
    summary={}
    for ticks in (100,300):
        by_band={}
        for band in ('low','middle','high'):
            subset=[r for r in rows if r[0]==ticks and r[1]==band]
            by_band[band]=dict(decisions=len(subset),gf_chance=mean(r[2] for r in subset),
                               ga_chance=mean(r[3] for r in subset))
        # A game's decisions and overlapping future windows stay together in the bootstrap.
        seeds=sorted({r[4] for r in rows})
        counts=np.zeros((len(seeds),2,3))
        for t,band,gf,ga,seed in rows:
            if t==ticks and band in ('low','high'):
                counts[seeds.index(seed),int(band=='high')]+=[1,gf,ga]
        rng=np.random.default_rng(92142)
        sample=counts[rng.integers(0,len(seeds),(5000,len(seeds)))].sum(axis=1)
        sample=sample[(sample[:,:,0]>0).all(axis=1)]
        rates=sample[:,:,1:]/sample[:,:,:1]
        diff=rates[:,1]-rates[:,0]
        by_band['high_minus_low_95pct']=dict(zip(('gf','ga'),np.quantile(diff,[.025,.975],axis=0).T.tolist(),strict=True))
        summary[str(ticks//10)]=by_band
    return summary


def main():
    folder=OUT/'risk-and-future-score'
    folder.mkdir(exist_ok=True)
    wait(OUT/'model.json')
    model=read(OUT/'model.json')
    development=[probability(r,model) for p in sorted((OUT/'train').glob('match-*.json')) for r in read(p)]
    cuts=np.quantile(development,[.25,.75]).tolist()
    frozen_json(folder/'design.json',dict(cuts=cuts,method='Freeze low and high settled-turnover forecast thresholds '
        'from the training distribution. On each independent forty, compare the probability of either team scoring '
        'within ten and thirty simulated seconds among selected logged choices, including subsequent play after '
        'stoppages. Exclude incomplete windows. Resample whole fixtures for the high-minus-low intervals. This '
        'validates association with goals and cannot establish a causal effect of choosing a button.'))
    report={}
    for group in ('screen','confirmation'):
        while not (OUT/'results.json').exists() or group not in read(OUT/'results.json'):
            sleep(10)
        paths=sorted(PASS.glob(f'{group}-*/challenger/match-*.json'))
        assert len(paths)==40
        with ProcessPoolExecutor(2) as pool:
            rows=[r for group_rows in pool.map(score_game,[(group,p,model,cuts) for p in paths]) for r in group_rows]
        report[group]=summarize(rows)
        save(folder/'results.json',report)
        print(group,report[group],flush=True)


if __name__=='__main__':
    main()
