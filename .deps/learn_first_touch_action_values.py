"""Fit goal-return differences between one-token choices and test complete action coverage."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np

from bootstrap_support_role import wait
from collect_first_touch_action_values import OUT as DATA,sources
from compare_clean_defenses import frozen_json
from fit_counterattack_exposure import OUT as STUDY
from match_store import load_match,save
from measure_first_touch_kick_window import OUT as PHASE
from play_crowded_warning import read
from regain_action_value import choice,features

OUT=DATA/'learned-estimate'


def cases(path,stage,config):
    game=load_match(path);rows=game['decisions'];records=read(DATA/stage/f"seed-{game['seed']}.json")['records']
    for r in records:
        r['x'],_=features(rows,r['tick'],r['tag'],config)
        assert set(r['x'])==set(r['arms'])
        r['clean']=rows[r['tick']]['state']['score'][1]==0
    return records


def fit(rows):
    xs=[];ys=[]
    for r in rows:
        points=np.array([r['x'][k] for k in r['arms']])
        labels=np.array([[.5*(a['delta5'][i]+a['v5'][i])+.5*(a[z]+a['v15'][i])
                           for i,z in enumerate(('gf','ga'))] for a in r['arms'].values()])
        xs.extend((points-points.mean(0))/np.sqrt(len(points)))
        ys.extend((labels-labels.mean(0))/np.sqrt(len(labels)))
    x,y=np.array(xs),np.array(ys)
    scale=np.maximum(.08,np.sqrt((x*x).sum(0)/len(rows)));z=x/scale
    w=np.linalg.solve(z.T@z+35*np.eye(z.shape[1]),z.T@y)
    return dict(scale=scale.tolist(),weights=w.T.tolist(),ga_tolerance=.01)


def evaluate(rows,model):
    result={k:Counter() for k in ('current','ranked')}
    by_action=Counter()
    for r in rows:
        original=r['tag']['original']
        ranked=choice(r['x'],r['tag'],model,r['clean'])
        button=ranked[0] if ranked else original
        if ranked:by_action[button]+=1
        for arm,k in [('current',original),('ranked',button)]:
            v=r['arms'][k]
            result[arm].update(changed=k!=original,gf=v['gf'],ga=v['ga'],lost=v['own_half_loss'],advanced=v['advanced'],
                               safe_outlet=v['outlet'] and not v['own_half_loss'],
                               clean_goal_cost=v['ga'] if r['clean'] else 0)
    a,b=result.values()
    return dict(n=len(rows),fixtures=len({r['seed'] for r in rows}),totals=result,changes=by_action,
                qualifies=bool(b['changed']>=8 and b['ga']<=a['ga'] and b['gf']-b['ga']>=a['gf']-a['ga'] and
                    (b['ga']<a['ga'] or b['gf']>a['gf']) and b['clean_goal_cost']<=a['clean_goal_cost']))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    frozen_json(OUT/'design.json',dict(method='Learn two regularized per-state-centered action-value heads from paired goals and the scoring critic, with equal weight on 5-second and 15-second bootstrapped returns. Rank by goals for minus goals against, doubling concession cost while a clean sheet remains. Choose one action-change margin on four match-grouped training folds. At evaluation compare actual 15-second score changes, separately report safe outlets and progress, and require no additional concessions or reduced goal difference plus a strict goal improvement per held group.'))
    wait(PHASE/'kick-estimate/models.json')
    config=dict(exposure=read(STUDY/'model.json'),kick=read(PHASE/'kick-estimate/models.json')['models']['raw'])
    totals={}
    for stage,paths in sources().items():
        wait(DATA/(stage+'.json'))
        with ProcessPoolExecutor(3) as pool:rs=[r for batch in pool.map(partial(cases,stage=stage,config=config),paths) for r in batch]
        if stage=='train':
            seeds=sorted({r['seed'] for r in rs});np.random.default_rng(10686).shuffle(seeds)
            folds={s:j%4 for j,s in enumerate(seeds)};returns=Counter()
            for j in range(4):
                head=fit([r for r in rs if folds[r['seed']]!=j]);held=[r for r in rs if folds[r['seed']]==j]
                for c in (.015,.04,.085):
                    a,b=evaluate(held,dict(**head,cut=c))['totals'].values()
                    returns[c]+=b['gf']-a['gf']-(b['ga']-a['ga'])-(b['clean_goal_cost']-a['clean_goal_cost'])
            cut=max(returns,key=lambda c:(returns[c],c))
            model=dict(**fit(rs),cut=cut)
            frozen_json(OUT/'model.json',dict(**config,rank=model))
            save(OUT/'training-folds.json',{str(c):v for c,v in returns.items()})
        totals[stage]=evaluate(rs,model)
        save(OUT/(stage+'.json'),totals[stage]);print(stage,totals[stage],flush=True)
    save(OUT/'decision.json',dict(qualified=all(totals[k]['qualifies'] for k in ('check','repeat')),groups=totals))


if __name__=='__main__':main()
