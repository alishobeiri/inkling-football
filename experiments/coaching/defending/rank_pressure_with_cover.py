"""Estimate whether a short personal or teammate press helps at a specific central turnover."""
from concurrent.futures import ProcessPoolExecutor
from math import dist, hypot
from time import sleep

import numpy as np

from compare_clean_defenses import frozen_json
from match_store import load_match, save
from play_crowded_warning import read
from probe_press_after_home_loss import OUT as PHYSICAL, PLAYER, REPEAT
from shot_preparation import metres

OUT=PHYSICAL/'rank-by-cover'
ARMS=('usual','personal','teammate')
METRICS=('goals_against','shots','regains','uncovered_runners','goals_for')
UTILITY=np.array([-1.5,-.20,.25,-.03,1.])


def vector(s,info):
    ball=metres(s['theirs'][info['carrier']])
    net=(-54.4,0.)
    length=max(.1,dist(net,ball))
    axis=((net[0]-ball[0])/length,(net[1]-ball[1])/length)
    def lane(p):
        vx,vy=p[0]-ball[0],p[1]-ball[1]
        return vx*axis[0]+vy*axis[1],abs(vx*axis[1]-vy*axis[0])
    coverage=[lane(metres(p)) for j,(p,on) in enumerate(zip(s['ours'],s['ours_active']))
              if j not in (0,info['active']) and on]
    lateral=min((y for x,y in coverage if 0<x<length),default=20.)
    along,cross=lane(metres(s['ours'][info['active']]))
    runners=[metres(p) for j,(p,on) in enumerate(zip(s['theirs'],s['theirs_active']))
             if j not in (0,info['carrier']) and on and p[0]<s['ball'][0] and abs(metres(p)[1])<20]
    backs=[metres(p) for j,(p,on) in enumerate(zip(s['ours'],s['ours_active'])) if j and on]
    free=sum(min(dist(p,q) for q in backs)>4 for p in runners)
    velocity=metres(s['theirs_direction'][info['carrier']])
    return [info['depth'],info['width'],info['gap'],info['helper_gap'],along,cross,min(10.,lateral),free,
            velocity[0]*axis[0]+velocity[1]*axis[1]]


def pack(job):
    group,path=job
    measured=read(PHYSICAL/group/path.name)
    if not measured:
        return []
    g=load_match(path)
    rows=[]
    for r in measured:
        s=g['decisions'][r['tick']]['state']
        results=[]
        for name in ARMS:
            a=r['arms'][name]
            results.append([a['ga'],int(a['shot']),int(a['regain'] is not None),a['uncovered_runners'],a['gf']])
        rows.append((r['seed'],vector(s,r['info']),results))
    return rows


def choose(x,model,n,cut):
    ds=np.square((np.asarray(model['x'])-x)/model['scale']).sum(axis=1)
    order=np.argsort(ds,kind='stable')[:n]
    weights=1/(1+ds[order]/max(1,np.median(ds[order])))
    outcomes=np.asarray(model['outcomes'])
    q=(np.tensordot(weights,outcomes[order],axes=(0,0))+8*outcomes.mean(axis=0))/(weights.sum()+8)
    gain=(q-q[0])@UTILITY
    best=int(np.argmax(gain))
    return best if gain[best]>cut else 0


def evaluate(records,arms):
    ys=np.asarray([r[2] for r in records])
    selected=ys[np.arange(len(ys)),arms]
    delta=selected-ys[:,0]
    return dict(n=len(ys),personal=int(np.count_nonzero(np.asarray(arms)==1)),
                teammate=int(np.count_nonzero(np.asarray(arms)==2)),
                counts=dict(zip(METRICS,map(int,selected.sum(axis=0)),strict=True)),
                utility_per_case=float(np.mean(delta@UTILITY)))


def main():
    OUT.mkdir(exist_ok=True)
    plan=read(PHYSICAL/'design.json')['groups']
    frozen_json(OUT/'design.json',dict(seeds=plan,arms=list(ARMS),metrics=list(METRICS),utility=UTILITY.tolist(),
        method='Learn from identical-state native outcomes for the usual controls, pressing with @ and '
        'calling a teammate. Inputs are observed before the action and include a goal-side covering defender, '
        'free support runners and approach angle. Fit on the first forty, select the neighborhood and minimum '
        'advantage on the second forty, freeze, then read the separate transfer group. Benchmark each fixed '
        'button. A five-second fixed-follow-up result requires a reactive test to establish match relevance.'))
    summaries={}
    for group,root,stage,arm in [('screen',PLAYER,'screen','challenger'),('confirmation',PLAYER,'confirmation','challenger'),
                                 ('transfer',REPEAT,'screen','current')]:
        results=PHYSICAL/'physical-results.json'
        while group not in read(results):
            sleep(5)
        paths=sorted(root.glob(f'{stage}-*/{arm}/match-*.json'))
        assert len(paths)==40 and [p.name for p in paths]==plan[group]
        with ProcessPoolExecutor(2) as pool:
            rows=[r for batch in pool.map(pack,[(group,p) for p in paths]) for r in batch]
        if group=='screen':
            x=np.array([r[1] for r in rows])
            model=dict(x=x.tolist(),scale=np.maximum(x.std(axis=0),[3,3,.8,1,1,.8,2,.8,.15]).tolist(),
                       outcomes=[r[2] for r in rows])
        fixed={name:evaluate(rows,[n]*len(rows)) for n,name in enumerate(ARMS)}
        summaries[group]=dict(fixed=fixed)
        if group=='confirmation':
            grid=[]
            for n in (12,32,64):
                for cut in (0.,.025,.06):
                    arms=[choose(r[1],model,n,cut) for r in rows]
                    grid.append(dict(neighbors=n,cut=cut,**evaluate(rows,arms)))
            eligible=[v for v in grid if v['personal']+v['teammate']>=8]
            if not eligible:
                summaries[group]['screening']='too few changes'
                save(OUT/'results.json',summaries)
                return
            best=max(eligible,key=lambda v:(v['utility_per_case'],v['cut'],v['neighbors']))
            model.update(neighbors=best['neighbors'],cut=best['cut'])
            frozen_json(OUT/'model.json',model)
            summaries[group].update(ranked=best,grid=grid)
        if group=='transfer':
            arms=[choose(r[1],model,model['neighbors'],model['cut']) for r in rows]
            summaries[group]['ranked']=evaluate(rows,arms)
        save(OUT/'results.json',summaries)
        if group!='screen':
            print(group,summaries[group]['ranked'],flush=True)


if __name__=='__main__':
    main()
