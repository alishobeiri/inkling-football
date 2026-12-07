"""Reconstruct what Inkling did when its intended central receiver actually got the ball."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist

from central_runner_cross import targets
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from football_loop import state
from match_store import load_match,save
from measure_first_defender_action_values import FRESH,MATCHES
from passing_targets import held_key
from play_crowded_warning import read
from shot_preparation import metres
from test_central_runner_from_the_wing import OUT as CROSS

OUT=CROSS/'first-actions-after-receiving'


def fixture(job):
    group,num,seed=job
    dest=OUT/group/f'seed-{seed}.json'
    if dest.exists():
        return read(dest)
    folder=FRESH/f'block-{num}' if group=='fresh' else MATCHES/f'{group}-{num}'/'challenger'
    source=folder/f'match-{seed}.json'
    records=[r for r in read(CROSS/group/f'seed-{seed}.json')['records'] if r['choices']['valued'] in ('p','h')]
    results=[]
    if records:
        g=load_match(source)
        with simulator_slot():
            env,keys,ids=setup(g,source)
            try:
                raw=env.reset()[0]
                cursor=0
                for r in records:
                    t=r['tick']
                    for row in g['decisions'][cursor:t]:
                        raw=env.step(ids[row['action']])[0][0]
                    cursor=t
                    snap=env.get_state()
                    initial=g['decisions'][t]['state']
                    assert state(raw,12,g['features'])==initial
                    k=r['choices']['valued']
                    route=targets(initial).get(k)
                    if route is None:
                        continue
                    buttons=r['arms'][k]['buttons']
                    observed=[]
                    for key in buttons:
                        observed.append(state(raw,12,g['features']))
                        raw=env.step(ids[keys[key]])[0][0]
                    end=state(raw,12,g['features'])
                    assert state_hash(end)==r['arms'][k]['end']
                    observed.append(end)
                    first=None
                    for age,s in enumerate(observed[1:],1):
                        if s['score']!=initial['score'] or s['mode']!='normal' or s['possession'][0]==1:
                            break
                        if s['possession'][0]==0 and s['possession'][1]!=initial['active']:
                            first=age
                            break
                    info=dict(seed=seed,tick=t,pass_key=k,passer=initial['active'],named=route['shirt'],
                              first_receiver=observed[first]['possession'][1] if first is not None else None,
                              goal_in_window=end['score'][0]>initial['score'][0])
                    if first is not None and info['first_receiver']==route['shirt'] and first<len(buttons):
                        possession=[0,route['shirt']]
                        decision=next((age for age in range(first,min(first+5,len(buttons)))
                            if all(s['possession']==possession and s['mode']=='normal' and s['score']==initial['score']
                                   for s in observed[first:age+1]) and observed[age]['active']==route['shirt']),None)
                        if decision is not None:
                            s=observed[decision];me=metres(s['ours'][s['active']])
                            keeper=metres(s['theirs'][0])
                            info.update(age=decision,first_button=buttons[decision],heading=held_key(s),
                                depth=round(54.4-me[0],1),width=round(abs(me[1]),1),
                                keeper_distance=round(dist(me,keeper),1),
                                nearest_outfielder=round(min(dist(me,metres(p)) for j,(p,on) in
                                    enumerate(zip(s['theirs'],s['theirs_active'])) if j and on),1))
                            following=[]
                            for age in range(decision,min(decision+10,len(buttons))):
                                z=observed[age]
                                if z['score']!=initial['score'] or z['mode']!='normal' or z['possession']!=possession or z['active']!=route['shirt']:
                                    break
                                following.append(buttons[age])
                            info['first_second_buttons']=''.join(following)
                            info['shot_requested_while_receiving']='s' in following
                    results.append(info)
                    env.set_state(snap)
                    raw=env.unwrapped.observation()[0]
            finally:
                env.close()
    save(dest,results)
    return results


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(CROSS/'design.json')['groups']
    all_rows=[]
    for group,blocks in groups.items():
        (OUT/group).mkdir(exist_ok=True)
        jobs=[(group,i,s) for i,b in enumerate(blocks,1) for s in b]
        with ProcessPoolExecutor(2) as pool:
            all_rows.extend(r for batch in pool.map(fixture,jobs) for r in batch)
    totals=Counter()
    buttons=Counter()
    for r in all_rows:
        totals.update(planned_deliveries=1,named_receiver=int(r['first_receiver']==r['named']),
            controlled_named_reception=int('first_button' in r),goals_in_windows=int(r['goal_in_window']))
        if 'first_button' in r:
            buttons[r['first_button']]+=1
            totals['shoot_on_first_tick']+=r['first_button']=='s'
            totals['shoot_during_first_second_of_control']+=r['shot_requested_while_receiving']
            totals['goals_after_named_control']+=r['goal_in_window']
    save(OUT/'results.json',dict(totals=totals,first_actions=buttons,events=all_rows))
    print(totals,buttons,flush=True)


if __name__=='__main__':
    main()
