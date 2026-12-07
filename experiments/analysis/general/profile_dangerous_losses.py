"""Attribute goals to the prior own-half loss and compare with all losses of the same kind."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import dist,hypot
from statistics import median
from match_store import load_match,save
from play_crowded_warning import read
from shot_preparation import metres
from study_second_defender import OUT,files


def characterize(rows,last):
    s=rows[last]['state']
    n=s['possession'][1]
    i=last
    while i>0 and rows[i-1]['state']['possession']==[0,n] and rows[i-1]['state']['mode']=='normal':
        i-=1
    source='unknown'
    previous=None
    for p in range(i-1,max(-1,i-80),-1):
        z=rows[p]['state']
        if z['mode']!='normal' or z['score']!=s['score']:
            source='restart'
            break
        side,shirt=z['possession']
        if side!=-1:
            source=('regain' if side==1 else 'own_return' if shirt==n else 'teammate')
            previous=p
            break
    begin=rows[i]['state']
    pos=metres(begin['ours'][n])
    vel=metres(begin['ours_direction'][n])
    rivals=sorted((dist(metres(p),pos),j) for j,(p,on) in enumerate(zip(begin['theirs'],begin['theirs_active'])) if on)
    gap,rival=rivals[0]
    defender=metres(begin['theirs'][rival])
    rvel=metres(begin['theirs_direction'][rival])
    u=tuple((q-v)/max(.01,gap) for q,v in zip(defender,pos))
    speed=hypot(*vel)
    forward=sum(a*b for a,b in zip(u,vel))/max(.01,speed)
    closing=sum(a*(b-c) for a,b,c in zip(u,vel,rvel))
    orientation='stationary' if speed<.12 else 'front' if forward>=.5 else 'behind' if forward<=-.5 else 'side'
    return dict(first_tick=i,shirt=n,last_tick=last,source=source,previous_owner_tick=previous,
                action=rows[last]['action'],first_action=rows[i]['action'],heading_relative_to_rival=orientation,
                room=round(gap,2),closing_per_tick=round(closing,3),touch_ticks=last-i+1,
                depth=round((s['ball'][0]+1)*54.4,2),width=round(abs(metres(s['ball'])[1]),2),
                controlled=begin['active']==n,first_sprint='sprint' in begin['sticky'])


def trace(path):
    g=load_match(path)
    rows=g['decisions']+[dict(state=g['final_state'])]
    # Link using the same independently audited origin tick, including keeper parries.
    conceded={v['origin']['tick'] for v in GOALS() if v['seed']==g['seed'] and v['origin']['kind']=='own_half_turnover'}
    last=None
    lost={}
    for i,r in enumerate(rows):
        s=r['state']
        if s['mode']!='normal' or (i and s['score']!=rows[i-1]['state']['score']):
            last=None
        elif s['possession'][0]==0:
            last=i
        elif s['possession'][0]==1 and last is not None:
            if rows[last]['state']['ball'][0]<0:
                lost[last]=characterize(rows,last)
            last=None
    for tick in conceded-set(lost):
        lost[tick]=characterize(rows,tick)
        lost[tick]['goal_without_observed_loss']=True
    return [dict(seed=g['seed'],goal_conceded=t in conceded,**v) for t,v in sorted(lost.items())]


def GOALS():
    return read(OUT/'coverage-before-concessions.json')['goals']


def counts(rs,fn):
    sums=defaultdict(Counter)
    for r in rs:
        c=sums[fn(r)]
        c.update(losses=1,goals=int(r['goal_conceded']))
    return {str(k):dict(v,goals_per_100_losses=round(100*v['goals']/v['losses'],2)) for k,v in sums.items()}


def main():
    groups=files()
    with ProcessPoolExecutor(3) as pool:
        rs=[r for ps in groups.values() for batch in pool.map(trace,ps) for r in batch]
    assert sum(r['goal_conceded'] for r in rs)==49
    overall=dict(events=len(rs),generated_by=dict(source=counts(rs,lambda r:r['source']),
             facing=counts(rs,lambda r:r['heading_relative_to_rival']),
             depth=counts(rs,lambda r:'under 20 m' if r['depth']<20 else '20 to 35 m' if r['depth']<35 else 'over 35 m'),
             room=counts(rs,lambda r:'under 2 m' if r['room']<2 else '2 to 4 m' if r['room']<4 else 'over 4 m'),
             depth_and_source=counts(rs,lambda r:(r['source'],'inside 25 m' if r['depth']<25 else 'beyond 25 m'))),
             continuous_sets={name:counts([r for r in rs if f(r)],lambda r:r['source']) for name,f in
                [('brief',lambda r:r['touch_ticks']<=5),('sustained',lambda r:r['touch_ticks']>5)]})
    save(OUT/'losses-before-concessions.json',dict(summary=overall,events=rs))
    print(overall,flush=True)


if __name__=='__main__':
    main()
