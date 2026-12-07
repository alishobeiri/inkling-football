"""Estimate an action advantage from within-position differences in native hard-match returns."""
from collections import Counter
from math import dist
from time import sleep

import numpy as np

from compare_clean_defenses import frozen_json
from delivery_approach import displacement
from lead_reception import ahead, dot, unit
from match_store import load_match,save
from measure_first_defender_action_values import FRESH, MATCHES, OUT as TRIAL
from play_crowded_warning import read
from short_pass_projection import projected
from shot_preparation import metres

OUT=TRIAL/'learned-ranking'
METRICS=('goals_for','goals_against','stable_regain_by_8s','box_before_regain')
UTILITY=np.array([1.,-1.,.12,-.05])


def vector(s,tag,key,usual,motion):
    n,carrier=s['active'],tag['carrier']
    me=metres(s['ours'][n])
    ball=metres(s['theirs'][carrier])
    touch=projected(s,'theirs',carrier,6)
    axis=unit(-54.4-touch[0],-touch[1])
    duty=ahead(touch,axis,3.8)
    d=displacement(s,key,6,motion)
    towards=goal_side=blocked=nearer=0.
    if d is not None:
        end=ahead(me,d,1)
        towards=dist(me,touch)-dist(end,touch)
        blocked=dist(me,duty)-dist(end,duty)
        goal_side=dot(d,axis)
        nearer=float(dist(end,touch)<2.5)
    gap=dist(me,ball)
    ahead_of=me[0]-ball[0]
    press=float(key==tag['press']);cover=float(key==tag['cover'])
    return [float(key==usual),float(key==tag['original']),press,cover,float(key=='t'),float(key=='w'),
            float(d is not None),towards,blocked,goal_side,nearer,press*gap,cover*gap,
            press*ahead_of,cover*ahead_of,blocked*ahead_of,towards*gap]


def events(group):
    blocks=read(TRIAL/'design.json')[group]
    records=[]
    for j,seeds in enumerate(blocks,1):
        folder=FRESH/f'block-{j}' if group=='fresh' else MATCHES/f'{group}-{j}'/'challenger'
        for seed in seeds:
            cases=read(TRIAL/group/f'seed-{seed}.json')['records']
            if not cases:
                continue
            game=load_match(folder/f'match-{seed}.json')
            motion=game['features']['defend_wide_delivery']['approach_model']
            for c in cases:
                r=game['decisions'][c['tick']];tag=r['first_defender_at_loss']
                keys=tag['options'];u=c['choices']['usual']
                assert set(keys)==set(c['arms']) and r['reply']==u
                x=np.array([vector(r['state'],tag,k,u,motion) for k in keys])
                y=np.array([[c['arms'][k]['outcomes'][m] for m in METRICS] for k in keys],float)
                records.append((seed,c['tick'],keys,keys.index(u),x,y))
    return records


def fit(rows,penalty):
    x=np.concatenate([r[4]-r[4].mean(0) for r in rows])
    y=np.concatenate([r[5]-r[5].mean(0) for r in rows])
    scale=np.maximum(.33,x.std(0))
    x=x/scale
    coef=np.linalg.solve(x.T@x+penalty*np.eye(x.shape[1]),x.T@y)
    return dict(scale=scale.tolist(),weights=coef.tolist(),penalty=penalty)


def evaluate(rows,model=None,cut=0):
    total=np.zeros(len(METRICS),int);changes=0;replies=Counter()
    for seed,t,keys,usual,x,y in rows:
        idx=usual
        if model:
            values=((x-x.mean(0))/model['scale'])@model['weights']@UTILITY
            proposed=int(values.argmax())
            if values[proposed]-values[usual]>cut:
                idx=proposed
        changes+=idx!=usual
        replies[keys[idx]]+=1
        total+=y[idx].astype(int)
    return dict(positions=len(rows),changes=changes,**dict(zip(METRICS,map(int,total),strict=True)),
                utility=float(total@UTILITY),replies=dict(replies))


def main():
    OUT.mkdir(exist_ok=True)
    plan=read(TRIAL/'design.json')
    frozen_json(OUT/'design.json',dict(groups={k:plan[k] for k in ('screen','confirmation','fresh')},
        utility=dict(zip(METRICS,UTILITY.tolist(),strict=True)),method=(
        'Use the paired eight-second outcome of every displayed native action. Subtract the average of '
        'the buttons at each identical simulator state before fitting ridge regression; this removes the '
        'common difficulty of the position. Features are visible at the opening, including the projected '
        'change in distance to the carrier and goal-side blocking point, available tackle or switch, '
        'and Inkling’s normal response. Train only on the first forty. Select the regression penalty and '
        'minimum predicted advantage on the second forty, requiring no extra concessions, no worse goal '
        'difference and higher utility. Freeze the ranking before looking at the prospective forty.')))
    models=[];chosen=None;report={}
    for group in ('screen','confirmation','fresh'):
        while not (TRIAL/'returns.json').exists() or group not in read(TRIAL/'returns.json'):
            if (TRIAL/'completed.json').exists():
                return
            sleep(12)
        rows=events(group)
        normal=evaluate(rows)
        result=dict(usual=normal)
        if group=='screen':
            models=[fit(rows,p) for p in (6,24,96)]
        elif group=='confirmation':
            grid=[]
            for m in models:
                for cut in (.015,.045,.09):
                    v=evaluate(rows,m,cut)
                    grid.append((m,cut,v))
            ok=[(v['utility'],m['penalty'],cut,m,v) for m,cut,v in grid if v['changes']>=5 and
                v['goals_against']<=normal['goals_against'] and
                v['goals_for']-v['goals_against']>=normal['goals_for']-normal['goals_against'] and v['utility']>normal['utility']]
            if ok:
                _,_,cut,m,v=max(ok,key=lambda z:z[:3])
                chosen=dict(model=m,cut=cut)
                result['ranked']=v
            result['candidates']=[dict(penalty=m['penalty'],cut=cut,result=v) for m,cut,v in grid]
            frozen_json(OUT/'selection.json',dict(chosen=chosen))
        elif chosen:
            result['ranked']=evaluate(rows,chosen['model'],chosen['cut'])
        report[group]=result
        save(OUT/'results.json',report)
        print(group,result.get('ranked',normal),flush=True)


if __name__=='__main__':
    main()
