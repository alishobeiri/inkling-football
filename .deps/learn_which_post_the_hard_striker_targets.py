"""Estimate a shooting lane from public state, using native shot contacts for supervision."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import dist
from random import Random

import numpy as np

from compare_clean_defenses import frozen_json
from match_store import load_match,save
from opponent_receiver import weights
from play_crowded_warning import read
from qualify_inkling import ROOT
from qualify_unranked_defender_options import OUT as MATCHES
from shooting_lane import eligible,features,metres,predictions
from study_second_defender import LEDGER
from trace_ball_losses_on_the_two_order_player import OUT as CONTACTS

OUT=MATCHES/'which-post-the-hard-striker-targets'
OLD=ROOT/'runs/tinker-imitation/concession-risk/anticipate-shot/calibration.json'


@lru_cache(maxsize=1)
def old_model():
    cfg=read(OLD)['config']
    return weights(cfg['path'],cfg['sha256'])


def vector(s):
    base=features(s)
    warning,old=predictions(base,old_model())
    bx,by=metres(s['ball'])
    mirror=1 if by>=0 else -1
    kx,ky=metres(s['ours'][0])
    vx,vy=metres(s['ours_direction'][0])
    depth=54.4+bx
    keeper_depth=54.4+kx
    fraction=max(.12,min(1,(bx-kx)/depth))
    # Project the keeper onto the goal line along the ball-keeper ray.
    aligned=(by+(ky-by)/fraction)*mirror
    moving=(by+(ky+2*vy-by)/max(.12,min(1,(bx-kx-2*vx)/depth)))*mirror
    rival=s['possession'][1]
    ru,rv=metres(s['theirs_direction'][rival])
    body=(by+depth*rv/max(.25,-ru))*mirror
    open_side=-3.0 if aligned>0 else 3.0
    geometry=[fraction,keeper_depth/max(3,depth),np.clip(aligned,-12,12),np.clip(moving,-12,12),
              np.clip(body,-12,12),abs(by)/max(3,depth),open_side,float(old),float(warning)]
    return np.r_[base,geometry],float(old),open_side


def paths():
    plan=read(MATCHES/'design.json')
    held={};reserved=set()
    for phase in ('screen','confirmation'):
        held[phase]=[]
        for i,block in enumerate(plan[phase],1):
            folder=MATCHES/f'{phase}-{i}'/'challenger'
            assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==block
            for seed in block:
                name=f'match-{seed}.json'
                held[phase].append((folder/name,CONTACTS/phase/'native-touches'/name))
                reserved.add(seed)
    assert len(reserved)==80
    historical={}
    for name in ('physical-contacts','native-touches'):
        for d in sorted(LEDGER.rglob(name)):
            f=d.parent
            if not (f/'verified-decisions.json').exists() or not (f/'settings.json').exists():
                continue
            if read(f/'settings.json')['scenario']!='11_vs_11_hard_stochastic':
                continue
            for v in read(f/'verified-decisions.json'):
                seed=v['seed']
                src=f/f'match-{seed}.json'
                if v['verified_decisions']==3001 and seed not in reserved and (d/src.name).exists() and src.exists():
                    historical.setdefault(seed,(src,d/src.name))
    archive=list(sorted(historical.values()))
    Random(8703541).shuffle(archive)
    return dict(train=archive[len(archive)//5:],tune=archive[:len(archive)//5],**held)


def extract(job):
    group,match,native=job
    dest=OUT/group/match.name
    if dest.exists():
        return read(dest)
    g=load_match(match)
    log=read(native)
    rows=g['decisions']
    assert log['score']==g['score'] and log['seed']==g['seed']
    output=[]
    counts=Counter()
    for j,e in enumerate(log['touches']):
        if e['team']!=1 or e['action']!='shot' or e['type']!='kicked':
            continue
        counts['shots']+=1
        t=e['tick'];i=t-5
        if i<0 or t+1>=len(rows):
            continue
        s=rows[i]['state']
        if not eligible(s) or s['possession']!=[1,e['shirt']]:
            continue
        # All observations used in vector() precede the physical strike by 0.5 s.
        if any(r['state']['mode']!='normal' or r['state']['score']!=s['score'] or
               r['state']['possession'] not in ([1,e['shirt']],[-1,-1]) for r in rows[i:t+1]):
            continue
        counts['visible']+=1
        after=rows[t+1]['state']
        x,y=metres(after['ball'])
        dx,dy=metres(after['ball_direction'])
        if (j+1<len(log['touches']) and log['touches'][j+1]['tick']==t) or dx>=-.6 or x<=-54.4 or after['mode']!='normal':
            continue
        crossing=y+(54.4+x)*dy/(-dx)
        mirror=1 if s['ball'][1]>=0 else -1
        v,old,opened=vector(s)
        scored=any(t<goal<=t+30 and not any(f['action']=='shot' and f['team']==1 and t<f['tick']<goal
                                for f in log['touches'][j+1:]) for goal in log['conceded'])
        output.append(dict(tick=i,seed=g['seed'],target=float(np.clip(mirror*crossing,-3.66,3.66)),
                           raw=mirror*crossing,x=v.tolist(),old=old,open=opened,scored=scored))
    result=dict(counts=counts,shots=output)
    save(dest,result)
    return result


def fit(rows,penalty):
    a=np.array([r['x'] for r in rows]);y=np.array([r['target'] for r in rows])
    mean=a.mean(0);scale=a.std(0).clip(.05)
    x=((a-mean)/scale).clip(-5,5)
    w=np.linalg.solve(x.T@x+penalty*np.eye(x.shape[1]),x.T@(y-y.mean()))
    return dict(mean=mean.tolist(),scale=scale.tolist(),weights=w.tolist(),intercept=y.mean().item())


def estimate(x,model):
    return float(np.clip(np.clip((np.array(x)-model['mean'])/model['scale'],-5,5)@model['weights']+model['intercept'],-3.66,3.66))


def compare(rows,model):
    target=np.array([r['target'] for r in rows])
    separated=abs(target)>.75
    scored=np.array([r['scored'] for r in rows],bool)
    arms={'centre':np.zeros(len(rows)),'older_model':np.array([r['old'] for r in rows]).clip(-3.66,3.66),
          'opposite_keeper':np.array([r['open'] for r in rows]),'physical':np.array([estimate(r['x'],model) for r in rows])}
    results={}
    for k,val in arms.items():
        error=abs(val-target)
        results[k]=dict(mae=float(error.mean()),correct_side=int(sum((val*target>0)&separated)),
                        conditional_goal_mae=float(error[scored].mean()) if scored.any() else None)
    return dict(shots=len(rows),away_from_centre=int(separated.sum()),shots_followed_by_goal=int(scored.sum()),arms=results)


def main():
    OUT.mkdir(exist_ok=True)
    groups=paths()
    frozen_json(OUT/'design.json',dict(groups={k:[str(p.relative_to(ROOT)) for p,_ in v] for k,v in groups.items()},
        method=('Use distinct seeds. Predict the projected goal-line intercept of a native opposing shot from '
                'public observations 0.5 seconds before release. Cap the intercept at the post on wide shots. '
                'Train only on earlier verified Hard matches and choose ridge strength using separate earlier matches. '
                'Evaluate accuracy conditional on a shot, including saved and missed attempts, in two groups of forty. '
                'Before trying a defender prompt, require lower mean absolute error than the centre, opposite '
                'the keeper and the previous medium-trained estimator on both held groups.')))
    rows={}
    with ProcessPoolExecutor(3) as pool:
        for group,files in groups.items():
            (OUT/group).mkdir(exist_ok=True)
            results=list(pool.map(extract,[(group,p,n) for p,n in files]))
            rows[group]=[r for result in results for r in result['shots']]
            print(group,len(files),len(rows[group]),flush=True)
    trials=[(compare(rows['tune'],m)['arms']['physical']['mae'],pen,m)
            for pen in (3,15,60,240,960) for m in [fit(rows['train'],pen)]]
    _,pen,model=min(trials,key=lambda q:q[0])
    save(OUT/'model.json',model)
    scores={k:compare(v,model) for k,v in rows.items()}
    advance=all(all(scores[k]['arms']['physical']['mae']<scores[k]['arms'][ref]['mae']
                for ref in ('centre','older_model','opposite_keeper')) for k in ('screen','confirmation'))
    save(OUT/'results.json',dict(penalty=pen,scores=scores,advance=advance))
    print(scores['screen'],scores['confirmation'],advance,flush=True)


if __name__=='__main__':
    main()
