"""Trace the first central entry of each opponent attack while Inkling still has a clean sheet."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist

from match_store import load_match, save
from play_crowded_warning import read
from qualify_coached_delivery import OUT as BASE
from qualify_hard_demonstration_read import OUT as EARLIER
from qualify_inkling import file_hash
from qualify_own_half_outlet_evidence import OUT as PASS
from shot_preparation import metres

OUT=BASE/'central-entries-before-a-first-concession'


def entries(rows):
    """At most one alarm per attack. A stoppage or 0.5 s of our possession resets it."""
    armed=True
    own_ticks=0
    for i,row in enumerate(rows):
        s=row['state']
        if s['score'][1]:
            break
        if s['mode']!='normal' or (i and s['score']!=rows[i-1]['state']['score']):
            armed=True
            own_ticks=0
            continue
        side,shirt=s['possession']
        own_ticks=own_ticks+1 if side==0 else 0
        if own_ticks>=5:
            armed=True
        if not armed or side!=1 or shirt<=0:
            continue
        x,y=metres(s['ball'])
        if not 0<=x+54.4<=28 or abs(y)>20:
            continue
        armed=False
        yield i


def opening(rows,i):
    s=rows[i]['state']
    ball=metres(s['ball'])
    actor=s['active']
    carrier=s['possession'][1]
    kind='restart or loose ball'
    for r in reversed(rows[max(0,i-40):i]):
        previous=r['state']
        if previous['score']!=s['score'] or previous['mode']!='normal':
            break
        side,shirt=previous['possession']
        if side==-1:
            continue
        if side==0:
            kind='takeaway'
        elif shirt==carrier:
            kind='carry'
        else:
            kind='wide pass' if abs(metres(previous['ball'])[1])>17 else 'central pass'
        break
    defenders=sorted((dist(metres(p),ball),j) for j,(p,on) in enumerate(zip(s['ours'],s['ours_active'])) if j and on)
    cover=[(g,j) for g,j in defenders if metres(s['ours'][j])[0]<ball[0]]
    keeper=metres(s['ours'][0])
    mx,my=metres(s['ours'][actor])
    nearest,helper=defenders[0]
    return dict(kind=kind,carrier=carrier,actor=actor,x=round(ball[0],2),y=round(ball[1],2),
        active_gap=round(dist((mx,my),ball),2),active_goal_side=mx<=ball[0],
        closest=helper,nearest_gap=round(nearest,2),cover_gap=round(cover[0][0],2) if cover else None,
        keeper_depth=round(54.4+keeper[0],2),keeper_gap=round(dist(keeper,ball),2),
        controlled_keeper=actor==0,outfielder_closer=nearest+1<dist(keeper,ball),score=s['score'],
        first_button=rows[i]['reply'])


def analyze(path):
    g=load_match(path)
    rows=g['decisions']+[dict(state=g['final_state'])]
    events=[]
    for i in entries(rows):
        item=opening(rows,i)
        own=0
        regained=None
        goal=None
        for j in range(i+1,len(rows)):
            s=rows[j]['state']
            if s['score']!=item['score']:
                if s['score'][1]>0:
                    goal=j
                break
            if s['mode']!='normal':
                break
            own=own+1 if s['possession'][0]==0 else 0
            if own>=5:
                regained=j
                break
        events.append(dict(seed=g['seed'],tick=i,**item,goal_tick=goal,
            goal_by_8s=goal is not None and goal-i<=80,regain_by_8s=regained is not None and regained-i<=80))
    assert sum(e['goal_tick'] is not None for e in events)<=1
    return events,int(g['score'][1]>0),g['score']


def groups():
    return [('prior_screen',BASE,'screen','challenger'),('prior_confirm',BASE,'confirmation','challenger'),
            ('hard_demo',EARLIER,'screen','current'),('outlet_screen',PASS,'screen','current'),
            ('outlet_confirm',PASS,'confirmation','current')]


def counts(events):
    return dict(entries=len(events),goals=sum(e['goal_tick'] is not None for e in events),
                goals_by_8s=sum(e['goal_by_8s'] for e in events),regain_by_8s=sum(e['regain_by_8s'] for e in events))


def summarize(events):
    out=dict(all=counts(events))
    for key in ('kind','controlled_keeper','active_goal_side'):
        out[key]={str(k):counts([e for e in events if e[key]==k]) for k in sorted({r[key] for r in events})}
    out['keeper_with_closer_outfielder']=counts([e for e in events if e['controlled_keeper'] and e['outfielder_closer']])
    out['outfielder_goal_side_within_4m']=counts([e for e in events if e['cover_gap'] is not None and e['cover_gap']<=4])
    return out


def main():
    OUT.mkdir(exist_ok=True)
    reference=file_hash(BASE/'player/features.json')
    series=read(PASS/'selected-hard-series.json')
    assert series['feature_sha256']==reference
    expected={r['seed']:r['score'] for group in series['cohorts'].values() for r in group}
    seen={}
    cases=[]
    result={}
    for name,study,stage,arm in groups():
        paths=[]
        for n,seeds in enumerate(read(study/'design.json')[stage],1):
            folder=study/f'{stage}-{n}'/arm
            assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
            assert file_hash(folder/'features.json')==reference
            paths.extend(folder/f'match-{seed}.json' for seed in seeds)
        with ProcessPoolExecutor(2) as pool:
            batch=list(pool.map(analyze,paths))
        ev=[e for group,_,_ in batch for e in group]
        result[name]=dict(first_concessions=sum(k for _,k,_ in batch),**summarize(ev))
        for path,(_,_,score) in zip(paths,batch,strict=True):
            seed=int(path.stem[6:])
            assert seed not in seen
            seen[seed]=score
        cases.extend(ev)
    assert seen==expected and len(seen)==200
    total=dict(first_concessions=sum(v[1]>0 for v in seen.values()),**summarize(cases))
    save(OUT/'observed-entries.json',dict(verified_games=len(seen),groups=result,total=total,events=cases,
        method='First controlled opposition ball inside 28 m of our goal line and 20 m of the middle before '
        'the first goal against. Re-arm only after a dead ball, goal or five consecutive ticks of our possession. '
        'Classify entry from the last observed possession inside four seconds. Attribute a goal only before '
        'our next established regain, a restart or our goal. Record keeper and outfielder geometry at the '
        'entry itself. Include retained clean sheets in the denominators.'))
    print(total,flush=True)


if __name__=='__main__':
    main()
