"""Fit native five-second outcome probabilities and verify action ranking on unseen fixtures."""
from collections import Counter
from statistics import mean
import json
import sys

from compare_clean_defenses import frozen_json
from fit_first_touch_danger import fit
from measure_delivery_alternatives import OUT,fixtures
from pass_delivery_value import BUTTONS,compare,estimates


def load(stage):
    return [dict(seed=g['seed'],**r) for p in fixtures()[stage]
            for g in [json.loads((OUT/stage/p.name).read_text())] for r in g['records']]


def outcome(arm):
    return dict(touch=bool(arm['next_touch'] and arm['next_touch'][0]==0),loss=arm['loss'],
                advanced=arm['advanced'],long_loose=arm['long_loose'])


def assess(rows,model):
    counts={k:Counter() for k in ('current','forecast')}; change=Counter(); brier=Counter(); samples=0
    for r in rows:
        orig=r['original'];geom=r['routes']; choice=compare(geom,orig,model);best=choice[0] if choice else orig
        if orig!=best:change[orig+'->'+best]+=1
        for label,k in [('current',orig),('forecast',best)]:
            a=r['arms'][k];counts[label].update(outcome(a));counts[label].update(kicked=a['kicked'],gf=a['gf'],ga=a['ga'])
        for k,route in geom.items():
            forecast=estimates(route,model['heads'][k]);truth=outcome(r['arms'][k]);samples+=1
            for h,p in forecast.items():
                brier[h]+=(p-truth[h])**2
                brier[h+'_button_mean']+=(model['means'][k][h]-truth[h])**2
    return dict(positions=len(rows),matches=len({r['seed'] for r in rows}),changes=sum(change.values()),pairs=dict(change),
                totals=counts,brier={k:round(v/samples,4) for k,v in brier.items()})


def main():
    train=load('train');tune=load('tune');heads={};means={}
    for k in BUTTONS:
        ex=[(r['routes'][k]['features'],outcome(r['arms'][k])) for r in train if k in r['routes']]
        heads[k]={h:fit([(x,int(y[h])) for x,y in ex]) for h in ex[0][1]}
        means[k]={h:mean(y[h] for _,y in ex) for h in ex[0][1]}
    model=dict(heads=heads,means=means); options=[]
    for cut in (.05,.15,.25,.35):
        result=assess(tune,dict(model,cut=cut));a,b=result['totals'].values()
        score=b['touch']-a['touch']-1.5*(b['loss']-a['loss'])+.5*(b['advanced']-a['advanced'])
        options.append(dict(cut=cut,score=score,changes=result['changes']))
    viable=[r for r in options if r['changes']>=10]; model['cut']=max(viable or options,key=lambda r:(r['score'],r['cut']))['cut']
    frozen_json(OUT/'model.json',model)
    if '--freeze-only' in sys.argv:
        print('Frozen on development fixtures', model['cut'], options, flush=True)
        return
    results={stage:assess(rs,model) for stage,rs in [('train',train),('tune',tune)]}
    for stage in ('screen','confirm'):results[stage]=assess(load(stage),model)
    frozen_json(OUT/'physical-results.json',dict(thresholds=options,cut=model['cut'],groups=results))
    for stage,r in results.items():print(stage,r['positions'],r['changes'],r['totals'],flush=True)

if __name__=='__main__':main()
