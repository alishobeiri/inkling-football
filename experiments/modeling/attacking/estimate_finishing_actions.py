"""Learn the eight-second scoring probability of each available finishing action."""
from collections import Counter,defaultdict
from math import dist
from time import sleep

import numpy as np

from collect_finishing_action_values import OUT
from compare_clean_defenses import frozen_json
from hard_evals import verified_game, read, signature
from hard_finishing_evals import PACK
from match_store import save
from pass_release_routes import route
from passing_targets import held_key
from short_pass_projection import UNIT,projected
from shot_preparation import metres

GOAL=(54.4,0.)


def kind(k):
    return 'shoot' if k=='s' else 'pass' if k=='p' else 'carry'


def inputs(state, button):
    x,y=ball=metres(state['ball'])
    distance=dist(ball,GOAL)
    towards=((54.4-x)/distance,-y/distance)
    rivals=[metres(p) for j,(p,on) in enumerate(zip(state['theirs'],state['theirs_active'])) if j and on]
    keeper=metres(state['theirs'][0])
    closest=min(dist(ball,q) for q in rivals)
    screens=[abs((a-x)*towards[1]-(b-y)*towards[0]) for a,b in rivals
             if 0<(a-x)*towards[0]+(b-y)*towards[1]<distance]
    room=min([5.,*screens])/5
    angle=abs(y)/distance
    near=max(0,1-distance/28)
    pressured=1-min(5,closest)/5
    basic=[near,angle,pressured,room,min(10.,dist(keeper,GOAL))/10]
    shoot,passed,carry=[float(kind(button)==k) for k in ('shoot','pass','carry')]
    h=held_key(state)
    aim=UNIT[h if button in '5ps' else button]
    alignment=sum(a*b for a,b in zip(towards,aim))
    lane=receipt=progress=0.
    if passed:
        outlet=route(state,h,'p')
        if outlet:
            lane=min(5,outlet['lane'])/5
            receipt=min(6,outlet['room'])/6
            target=projected(state,'ours',outlet['shirt'],4)
            progress=max(-1,min(1,(distance-dist(target,GOAL))/12))
    # Shared state estimates scoring potential. Interaction terms rank actions within it.
    return [*basic,shoot,passed,shoot*near,shoot*angle,shoot*room,shoot*alignment,
            carry*alignment,carry*pressured,passed*lane,passed*receipt,passed*progress]


def examples(phase):
    dest=OUT/(phase+'-examples.json')
    if dest.is_file():
        return read(dest)
    while not (OUT/(phase+'-coverage.json')).is_file():
        sleep(2)
    from pathlib import Path
    rows=[]
    for group in read(OUT/'fixtures.json')['groups'][phase]:
        for seed in group['seeds']:
            measured=read(OUT/phase/f'seed-{seed}.json')['records']
            if not measured:
                continue
            game=verified_game(Path(group['path']),seed)
            for r in measured:
                s=game['decisions'][r['tick']]['state']
                rows.append(dict(seed=seed,tick=r['tick'],usual=r['choices']['usual'],options={
                    k:dict(x=inputs(s,k),outcomes=arm['outcomes']) for k,arm in r['arms'].items()}))
    frozen_json(dest,rows)
    return rows


def fit(rows):
    actions=[(k,v) for r in rows for k,v in r['options'].items()]
    x=np.array([v['x'] for _,v in actions])
    y=np.array([int(v['outcomes']['goals_for']>0) for _,v in actions])
    mean=x.mean(0)
    scale=np.maximum(.1,x.std(0))
    x=np.column_stack([np.ones(len(y)),(x-mean)/scale])
    b=np.zeros(x.shape[1])
    regularizer=np.diag([.001]+[8.]*(len(b)-1))
    for _ in range(30):
        p=1/(1+np.exp(-np.clip(x@b,-30,30)))
        step=np.linalg.solve(x.T@((p*(1-p))[:,None]*x)+regularizer, x.T@(y-p)-regularizer@b)
        b+=step
        if np.linalg.norm(step)<1e-7:
            break
    prior={a:float((1+sum(y[i] for i,(k,_) in enumerate(actions) if kind(k)==a))/
                   (2+sum(kind(k)==a for k,_ in actions))) for a in ('shoot','pass','carry')}
    return dict(mean=mean.tolist(),scale=scale.tolist(),b=b.tolist(),action_prior=prior)


def predict(model,features):
    x=(np.array(features)-model['mean'])/model['scale']
    return float(1/(1+np.exp(-np.clip(model['b'][0]+x@model['b'][1:],-30,30))))


def evaluate(rows,models):
    counts=defaultdict(Counter)
    brier=prior=0.
    branches=changed=0
    for row,model in zip(rows,models,strict=True):
        ps={}
        for k,v in row['options'].items():
            ps[k]=predict(model,v['x'])
            y=int(v['outcomes']['goals_for']>0)
            brier+=(ps[k]-y)**2
            prior+=(model['action_prior'][kind(k)]-y)**2
            branches+=1
        best=max(sorted(ps),key=lambda k:(ps[k],k==row['usual']))
        changed+=best!=row['usual']
        for arm,k in [('usual',row['usual']),('shoot','s'),('value',best)]:
            counts[arm].update(row['options'][k]['outcomes'])
    a,b=counts['usual'],counts['value']
    return dict(positions=len(rows),branches=branches,changed=changed,brier=brier/branches,
                action_prior_brier=prior/branches,totals=counts,
                passed=bool(changed>=3 and brier<prior and b['goals_for']>a['goals_for'] and b['goals_against']<=a['goals_against']))


def main():
    frozen_json(OUT/'model-design.json',dict(public_pack=signature(PACK/'manifest.json'),
        method='Single logistic scoring head on all paired first actions. Hand-scaled observed field, keeper, '
        'pressure and passing geometry. Ridge coefficient eight applied to standardized features. Fit on the '
        'first forty opponent fixtures. Report leave-one-fixture-out Brier error and the measured return of '
        'the highest scoring action. Compare with smoothed per-action training priors and the ordinary hosted '
        'player. Use the same frozen model on the independent forty. A model earns a prompt trial only if both '
        'groups beat the action-prior Brier error, change at least three buttons, score more goals, and '
        'concede no more. All action rankings here are diagnostics until hosted Inkling actually chooses.'))
    train=examples('fit')
    seeds={r['seed'] for r in train}
    cross={seed:fit([r for r in train if r['seed']!=seed]) for seed in seeds}
    model=fit(train)
    saved=dict(fit=evaluate(train,[cross[r['seed']] for r in train]))
    frozen_json(OUT/'model.json',model)
    save(OUT/'model-results.json',saved)
    print('fit',saved['fit'],flush=True)
    holdout=examples('validation')
    assert not {r['seed'] for r in holdout}&seeds
    saved['validation']=evaluate(holdout,[model]*len(holdout))
    saved['advance_to_prompt']=saved['fit']['passed'] and saved['validation']['passed']
    save(OUT/'model-results.json',saved)
    print('validation',saved['validation'],'advance',saved['advance_to_prompt'],flush=True)


if __name__=='__main__':
    main()
