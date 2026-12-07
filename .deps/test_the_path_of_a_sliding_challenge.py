"""Compare actual hosted tackle choices with identical, verified native outcomes."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import dist,hypot
from pathlib import Path
from time import sleep

from compare_clean_defenses import frozen_json
from hard_evals import verified_game
from lead_reception import dot,unit
from match_store import save
from passing_targets import held_key
from play_crowded_warning import read
from player_context import KEY_TO_ACTION
from replay_contact_angles_on_fresh_hard_duels import OUT,TRAIN,STUDY,folders,prepare
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT
from shot_preparation import metres
from test_a_reachable_standing_or_sliding_challenge import SYSTEM as OLD,offer
from test_counterattack_outlet_context import cached_player

SYSTEM=('You defend the left goal as @. The direction held when sliding matters. '
        'Consider whether the ball or the rival is in your path. If you can block the attack '
        'on your feet, you keep the ability to react. Choose the button that protects the goal.'+MENU_SUFFIX)
METRICS=('goals_for','goals_against','stable_regain_by_8s','box_before_regain',
         'own_half_free_kicks','own_half_penalties','our_dismissals')
ARMS=('standing','old','geometry','examples')


def path_info(rows,t):
    s=rows[t]['state'];n=s['active'];rival=s['possession'][1]
    me=metres(s['ours'][n]);carrier=metres(s['theirs'][rival]);ball=metres(s['ball'])
    dx,dy=metres(s['theirs_direction'][rival]);speed=hypot(dx,dy)
    motion=unit(dx,dy)
    held=held_key(s)
    u=UNIT.get(held,(0,0))
    bv=metres(s['ball_direction'])
    future=tuple(a+2*b for a,b in zip(ball,bv))
    def ray(p):
        delta=(p[0]-me[0],p[1]-me[1])
        return dot(delta,u),abs(delta[0]*u[1]-delta[1]*u[0])
    along,across=ray(future);other,apart=ray(carrier)
    relative=unit(me[0]-carrier[0],me[1]-carrier[1])
    front=dot(relative,motion)
    approach='stationary' if speed<.12 else 'toward @' if front>.4 else 'away from @' if front<-.4 else 'across @'
    owned=False
    for row in reversed(rows[max(0,t-6):t]):
        old=row['state']
        if old['mode']!='normal' or old['score']!=s['score']:
            break
        if old['possession']==[0,n]:
            owned=True;break
    depth=ball[0]+54.4
    box=depth<=16.5 and abs(ball[1])<=20.16
    cover=sum(on and j not in (0,n) and metres(p)[0]<ball[0] and abs(metres(p)[1]-ball[1])<8
              for j,(p,on) in enumerate(zip(s['ours'],s['ours_active'])))
    vector=[dist(me,ball)/2, min(1.5,max(-1.5,along/2)),min(2,across)/2,
            min(1.5,max(-1.5,other/2)),min(2,apart)/2,front if speed>=.12 else 0,
            float(held is not None),float(owned),float(box),min(2,cover)/2]
    aim=('No movement direction is held. ' if held is None else
         f'Held direction {KEY_TO_ACTION[held].replace("_"," ")}. Relative to that line the projected ball '
         f'in 0.2 s is {along:+.1f} m ahead, {across:.1f} m across. The rival is {other:+.1f} m '
         f'ahead, {apart:.1f} m across. ')
    intro=(f"@ #{n}, {depth:.0f} m from our goal line, "+('inside' if box else 'outside')+
           f" the penalty area. Their #{rival} is "+('almost stationary' if approach=='stationary' else 'running '+approach)+
           f". {cover} other outfielders cover this lane goal-side. "+aim)
    if owned:
        intro+='@ controlled the ball within the last 0.6 s. '
    return vector,intro


def summaries(rows):
    totals={k:Counter() for k in ARMS}
    changed=Counter()
    for r in rows:
        for arm in ARMS:
            chosen=r['picks'][arm]
            changed[arm]+=chosen=='t'
            totals[arm].update(r['outcomes'][chosen])
    return dict(positions=len(rows),slides=changed,totals=totals)


def accept(report,name):
    a,b=report['totals']['standing'],report['totals'][name]
    return bool(report['slides'][name]>=3 and all(b[k]<=a[k] for k in
                ('goals_against','own_half_free_kicks','own_half_penalties','our_dismissals'))
                and b['goals_for']-b['goals_against']>=a['goals_for']-a['goals_against']
                and (b['goals_against']<a['goals_against'] or
                     (b['stable_regain_by_8s']>a['stable_regain_by_8s'] and b['box_before_regain']<=a['box_before_regain'])))


def training():
    dest=OUT/'training-duels.json'
    if dest.exists():
        return read(dest)
    examples=[]
    for i,block in enumerate(read(STUDY/'design.json')['screen'],1):
        folder=STUDY/f'screen-{i}'/'challenger'
        for seed in block:
            rows=read(TRAIN/'screen'/f'seed-{seed}.json')['records']
            if not rows:continue
            game=verified_game(folder,seed)
            for r in rows:
                x,_=path_info(game['decisions'],r['tick'])
                outcomes={name:{k:r['arms'][key]['outcomes'][k] for k in METRICS}
                          for name,key in [('standing',r['choices']['usual']),('slide','t')]}
                examples.append(dict(seed=seed,tick=r['tick'],x=x,outcomes=outcomes))
    assert len(examples)==read(TRAIN/'results.json')['screen']['positions']
    frozen_json(dest,examples)
    return examples


def neighbor_text(dataset,x,seed):
    neighbors=sorted((r for r in dataset if r['seed']!=seed),key=lambda r:(dist(x,r['x']),r['seed'],r['tick']))[:12]
    assert len(neighbors)==12
    parts=[]
    for arm in ('standing','slide'):
        a=Counter()
        for r in neighbors:
            a.update(r['outcomes'][arm])
        parts.append(f"{arm}: {a['goals_against']} goals against, {a['own_half_free_kicks']} home-half free kicks, "
                     f"{a['stable_regain_by_8s']} regains")
    return 'Next eight seconds in 12 similar earlier duels, each replayed both ways. '+'. '.join(parts)+'. '


def evaluate(phase,fs,dataset,names):
    out=OUT/('votes-'+phase);out.mkdir(exist_ok=True)
    def one(job):
        folder,seed=job
        dest=out/f'seed-{seed}.json'
        if dest.is_file():return read(dest)
        src=(TRAIN/'screen' if phase=='development' else OUT/phase)/dest.name
        while not src.is_file():sleep(3)
        measured=read(src)['records']
        records=[]
        if measured:
            game=verified_game(folder,seed)
        for r in measured:
            t=r['tick'];usual=r['choices']['usual'];original=offer(game,t)
            assert original and set(r['arms'])=={usual,'t'} and usual==game['decisions'][t]['reply']
            x,geo=path_info(game['decisions'],t)
            options=[f"{usual}={KEY_TO_ACTION[usual].replace('_',' ')}, stay on your feet",
                     't=slide using the current direction']
            evidence=neighbor_text(dataset,x,seed)
            votes={}
            picks={'standing':usual}
            for name in ('old',*names):
                if name=='old':
                    qs=original[2:4];sys=OLD
                else:
                    header=geo+(evidence if name=='examples' else '')
                    qs=[header+' | '.join(parts) for parts in (options,options[::-1])];sys=SYSTEM
                vs=[cache.choose(q,sys) for q in qs]
                assert all(k in r['arms'] for k in vs)
                votes[name]=vs;picks[name]=vs[0] if len(set(vs))==1 else usual
            for name in ('geometry','examples'):
                if name not in picks:picks[name]=usual
            records.append(dict(seed=seed,tick=t,votes=votes,picks=picks,
                outcomes={k:{m:r['arms'][k]['outcomes'][m] for m in METRICS} for k in r['arms']}))
        frozen_json(dest,records)
        return records
    cache=cached_player(fs[0])
    jobs=[(f,r['seed']) for f in fs for r in read(f/'verified-decisions.json')]
    try:
        with ThreadPoolExecutor(6) as pool:
            records=[r for block in pool.map(one,jobs) for r in block]
    finally:
        cache.db.close()
        for v in cache.specialists.values():v.db.close()
    return summaries(records)


def main():
    splits=prepare()
    data=training()
    names=('geometry','examples')
    report={}
    for phase,fs in [('development',[STUDY/f'screen-{i}'/'challenger' for i in (1,2)]),*splits.items()]:
        report[phase]=evaluate(phase,fs,data,names)
        save(OUT/'prompt-results.json',report)
        print(phase,report[phase],flush=True)
        if phase=='validation':
            eligible=[name for name in names if accept(report[phase],name)]
            names=tuple(sorted(eligible,key=lambda k:(report[phase]['totals'][k]['goals_against'],
                        -report[phase]['totals'][k]['stable_regain_by_8s'],report[phase]['totals'][k]['own_half_free_kicks'],
                        k!='geometry'))[:1])
            if not names:break
    save(OUT/'decision.json',dict(selected=list(names),advance='test' in report and accept(report['test'],names[0])))


if __name__=='__main__':
    main()
