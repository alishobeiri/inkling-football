"""Learn the paired five-second return of individual buttons at settled, pressured regains."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np

from compare_clean_defenses import frozen_json
from match_store import load_match
from play_crowded_warning import read
from settled_regain_outlet import inputs,ranking
from study_second_defender import files
from test_controls_after_regain import OUT
from bootstrap_support_role import wait

DEST=OUT/'action-values'


def value(a):
    return (-a['lost']+.65*a['linked']+.25*min(1.,a['home_ticks']/12)
            +.15*a['advanced']+1.5*a['gf']-2*a['ga'])


def labels(path,stage):
    game=load_match(path)
    rows=[]
    for r in read(OUT/stage/path.name):
        x=inputs(game['decisions'][r['tick']]['state'],r['tag'])
        assert set(x)<=set(r['results'])
        rows.append(dict(seed=r['seed'],tick=r['tick'],original=r['tag']['original'],tag=r['tag'],
                         x=x,arms={k:r['results'][k] for k in x}))
    return rows


def fit(rs):
    xs=[];ys=[]
    for r in rs:
        x=np.asarray(list(r['x'].values()))
        y=np.array([value(r['arms'][k]) for k in r['x']])
        xs.extend((x-x.mean(0))/np.sqrt(len(x)))
        ys.extend((y-y.mean())/np.sqrt(len(y)))
    x=np.array(xs);y=np.array(ys)
    scale=np.maximum(.08,np.sqrt((x**2).sum(0)/len(rs)))
    z=x/scale
    coef=np.linalg.solve(z.T@z+30*np.eye(z.shape[1]),z.T@y)
    return dict(weights=coef.tolist(),scale=scale.tolist())


def assess(rs,model,threshold):
    totals={a:Counter() for a in ('ordinary','ranked')}
    keys=Counter()
    for r in rs:
        q=ranking(r['x'],model)
        alt=max(q,key=q.get)
        original=r['original']
        pick=alt if q[alt]-q[original]>=threshold else original
        for name,k in [('ordinary',original),('ranked',pick)]:
            a=r['arms'][k];totals[name].update({z:a[z] for z in ('lost','linked','advanced','gf','ga')})
            totals[name]['utility']+=value(a)
        if pick!=original:keys[pick]+=1
    a,b=totals.values()
    return dict(n=len(rs),changed=sum(keys.values()),buttons=keys,counts=totals,
                gain=b['utility']-a['utility'],qualified=(sum(keys.values())>=10 and b['lost']<a['lost']
                and b['linked']>=a['linked'] and b['ga']<=a['ga'] and b['utility']>a['utility']))


def main():
    DEST.mkdir(exist_ok=True)
    frozen_json(DEST/'design.json',dict(reward='Lose the ball before the next stoppage -1; complete a teammate outlet +0.65; hold the ball for 12 of the next 50 ticks +0.25 proportionally; advance eight metres +0.15; score +1.5; concede -2.',
        method='Fit a match-grouped, per-position centered ridge estimate from every tested alternative to the same incumbent action. Exclude new shots, lofts and ground passes with a projected offside receiver. Include direction relative to body and pursuer, which side of the body holds the ball, recent pass input, and any receiver. Choose minimum gain by fivefold cross-validation on training fixtures, then freeze. Require fewer losses, at least as many teammate outlets, no extra concessions, higher utility and at least ten changes in each of the other forties before testing independently reacting Inkling.'))
    for stage,paths in files().items():
        wait(OUT/(stage+'.json'))
        with ProcessPoolExecutor(3) as pool:
            rows=[r for batch in pool.map(partial(labels,stage=stage),paths) for r in batch]
        if stage=='train':
            seeds=sorted({r['seed'] for r in rows})
            np.random.default_rng(53270).shuffle(seeds)
            folds={s:j%5 for j,s in enumerate(seeds)}
            cuts={c:0. for c in (.025,.1,.2,.35)}
            for i in range(5):
                m=fit([r for r in rows if folds[r['seed']]!=i])
                sample=[r for r in rows if folds[r['seed']]==i]
                for cut in cuts:cuts[cut]+=assess(sample,m,cut)['gain']
            cut=max(cuts,key=lambda c:(cuts[c],c))
            frozen_json(DEST/'model.json',dict(**fit(rows),threshold=cut,cv={str(k):v for k,v in cuts.items()}))
        m=read(DEST/'model.json')
        result=assess(rows,m,m['threshold'])
        frozen_json(DEST/(stage+'.json'),result)
        print(stage,result,flush=True)


if __name__=='__main__':
    main()
