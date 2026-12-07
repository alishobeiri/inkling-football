"""Replay two defensive buttons to see where each player goes when Inkling keeps reacting."""
from concurrent.futures import ProcessPoolExecutor
from math import dist

import numpy as np

from compare_clean_defenses import frozen_json
from delivery_approach import displacement
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from lead_reception import ahead, unit
from match_store import load_match, save
from measure_first_defender_action_values import FRESH, MATCHES
from play_crowded_warning import read
from qualify_inkling import file_hash
from short_pass_projection import projected
from shot_preparation import metres
from test_unranked_defender_options import OUT as REPLAYS

OUT=REPLAYS/'distance-after-one-button'
HORIZON=6


def record(job):
    from football_loop import state
    group,path=job
    dest=OUT/group/path.name
    if dest.exists():
        return read(dest)
    game=load_match(path)
    rows=game['decisions']
    records=read(REPLAYS/group/f"seed-{game['seed']}.json")['records']
    results=[]
    if records:
        model=game['features']['defend_wide_delivery']['approach_model']
        with simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                raw=env.reset()[0]
                cursor=0
                for r in records:
                    tick=r['tick']
                    for row in rows[cursor:tick]:
                        raw=env.step(ids[row['action']])[0][0]
                    cursor=tick
                    s=rows[tick]['state']
                    assert state(raw,12,game['features'])==s
                    snap=env.get_state()
                    actor=s['active']
                    side,carrier=s['possession']
                    assert side==1
                    me=metres(s['ours'][actor])
                    rival=metres(s['theirs'][carrier])
                    item=dict(seed=game['seed'],tick=tick,me=me,rival=rival,
                              inertia=projected(s,'ours',actor,HORIZON),
                              rival_inertia=projected(s,'theirs',carrier,HORIZON),moves={})
                    for key,arm in r['arms'].items():
                        env.set_state(snap)
                        assert arm['buttons'][0]==key
                        for j,button in enumerate(arm['buttons'],1):
                            raw=env.step(ids[keys[button]])[0][0]
                            if j==HORIZON:
                                z=state(raw,12,game['features'])
                                if key==r['choices']['usual']:
                                    assert z==rows[tick+j]['state']
                                item['moves'][key]=dict(
                                    held=ahead(me,displacement(s,key,HORIZON,model),1),
                                    actual=metres(z['ours'][actor]),rival=metres(z['theirs'][carrier]),
                                    same_shirt=z['active']==actor,same_carrier=z['possession']==[1,carrier],
                                    in_play=z['mode']=='normal' and z['score']==s['score'],
                                    buttons=arm['buttons'][:HORIZON])
                        assert state_hash(state(raw,12,game['features']))==arm['end']
                    results.append(item)
                    env.set_state(snap)
                    raw=env.unwrapped.observation()[0]
            finally:
                env.close()
    save(dest,results)
    return results


def projection(row,weights):
    inertia=np.array(row['inertia'])
    center=np.mean([m['held'] for m in row['moves'].values()],axis=0)
    rival=np.array(row['rival'])
    rival=rival+weights['rival']*(np.array(row['rival_inertia'])-rival)
    moves={k:inertia+weights['center']*(center-inertia)+weights['effect']*(np.array(m['held'])-center)
           for k,m in row['moves'].items()}
    return moves,rival


def fit(rows):
    # Within each matched pair, the average location and the effect of changing buttons
    # are orthogonal. Fit each scale separately using both horizontal coordinates.
    products={k:np.zeros(2) for k in ('center','effect','rival')}
    for row in rows:
        held=np.array([m['held'] for m in row['moves'].values()])
        actual=np.array([m['actual'] for m in row['moves'].values()])
        rival=np.array([m['rival'] for m in row['moves'].values()])
        for name,x,y in [
            ('center',held.mean(0)-row['inertia'],actual.mean(0)-row['inertia']),
            ('effect',held-held.mean(0),actual-actual.mean(0)),
            ('rival',np.array(row['rival_inertia'])-row['rival'],rival.mean(0)-row['rival'])]:
            products[name]+=[np.sum(x*y),np.sum(x*x)]
    return {k:float(np.clip(x/y,0,1.5)) for k,(x,y) in products.items()}


def gaps(me,rival):
    block=ahead(rival,unit(-54.4-rival[0],-rival[1]),3)
    return np.array([dist(me,rival),dist(me,block)])


def summarize(rows,weights):
    errors=[]
    pair_errors=[]
    same_shirt=same_carrier=in_play=0
    separation=[]
    for row in rows:
        positions,rival=projection(row,weights)
        actuals=[]
        helds=[]
        single=[]
        for k,m in row['moves'].items():
            actual=gaps(m['actual'],m['rival'])
            held=gaps(m['held'],row['rival_inertia'])
            one=gaps(positions[k],rival)
            errors.append([dist(m['actual'],m['held']),dist(m['actual'],positions[k]),
                           np.abs(held-actual).mean(),np.abs(one-actual).mean()])
            same_shirt+=m['same_shirt']
            same_carrier+=m['same_carrier']
            in_play+=m['in_play']
            actuals.append(actual)
            helds.append(held)
            single.append(one)
        def difference(p):
            return p[0]-p[1]
        pair_errors.append([np.abs(difference(estimated)-difference(actuals)).mean()
                            for estimated in (helds,single)])
        separation.append(dist(*[m['actual'] for m in row['moves'].values()]))
    endpoint_held,endpoint_single,gaps_held,gaps_single=np.mean(errors,axis=0)
    paired_held,paired_single=np.mean(pair_errors,axis=0)
    return dict(situations=len(rows),buttons=len(errors),same_controlled_player=same_shirt,
                opponent_still_has_ball=same_carrier,live=in_play,mean_actual_separation_m=np.mean(separation),
                defender_error_m=dict(held=endpoint_held,single=endpoint_single),
                gap_error_m=dict(held=gaps_held,single=gaps_single),
                paired_gap_difference_error_m=dict(held=paired_held,single=paired_single),
                passed=bool(endpoint_single<endpoint_held and gaps_single<gaps_held and paired_single<paired_held))


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(REPLAYS/'design.json')['groups']
    seeds=[s for blocks in groups.values() for b in blocks for s in b]
    assert len(seeds)==len(set(seeds))
    frozen_json(OUT/'design.json',dict(groups=groups,method=(
        'Replay both archived 8-second trajectories, verifying the saved end state. Measure shirt positions '
        'after 0.6 s including handoffs and regains. Fit three scales on development matches alone: average '
        'defender movement relative to inertia, the change caused by the first action, and rival movement. '
        'On each disjoint held set require lower average defender endpoint error, lower absolute distance '
        'error to rival and cover, and lower paired distance-difference error before testing a hosted prompt.')))
    digest=file_hash(MATCHES/'player/features.json')
    report={}
    for group,blocks in groups.items():
        (OUT/group).mkdir(exist_ok=True)
        jobs=[]
        for i,block in enumerate(blocks,1):
            source=FRESH/f'block-{i}' if group=='fresh' else MATCHES/f'{group}-{i}'/'challenger'
            assert file_hash(source/'features.json')==digest
            assert sorted(r['seed'] for r in read(source/'verified-decisions.json') if r['verified_decisions']==3001)==block
            jobs.extend((group,source/f'match-{s}.json') for s in block)
        with ProcessPoolExecutor(3) as pool:
            rows=[r for items in pool.map(record,jobs) for r in items]
        assert len(rows)==read(REPLAYS/'results.json')[group]['positions']
        if group=='screen':
            frozen_json(OUT/'development-fit.json',fit(rows))
        report[group]=summarize(rows,read(OUT/'development-fit.json'))
        save(OUT/'results.json',report)
        print(group,report[group],flush=True)
    save(OUT/'decision.json',dict(use_for_prompt=all(report[k]['passed'] for k in ('confirmation','fresh'))))


if __name__=='__main__':
    main()
