"""Verify the physical pass, engine-selected receiver and next contact after each prompted wing delivery."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from attribute_native_offside_touches import FUNCTION, TOUCH
from audit_short_pass_aim import observer
from central_runner_cross import targets
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from match_store import load_match, save
from measure_first_defender_action_values import FRESH, MATCHES
from passing_targets import held_key
from play_crowded_warning import read
from test_central_runner_from_the_wing import OUT as CROSS
from validate_pass_read_on_champion import native_contacts

OUT=CROSS/'button-to-physical-contact'
KICKS={'p':'short pass','h':'high pass'}


def record(job):
    group,num,seed=job
    file=OUT/group/f'seed-{seed}.json'
    if file.exists():
        return read(file)
    events=[r for r in read(CROSS/group/f'seed-{seed}.json')['records'] if r['choices']['valued'] in KICKS]
    done=[]
    if events:
        api=observer()
        from football_loop import state
        d=FRESH/f'block-{num}' if group=='fresh' else MATCHES/f'{group}-{num}'/'challenger'
        path=d/f'match-{seed}.json'
        g=load_match(path)
        with TemporaryDirectory() as tmp, simulator_slot():
            logfile=Path(tmp)/'touches'
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0];cursor=0
                for e in events:
                    t=e['tick']
                    for row in g['decisions'][cursor:t]:
                        raw=env.step(ids[row['action']])[0][0]
                    cursor=t
                    initial=g['decisions'][t]['state']
                    assert state(raw,12,g['features'])==initial
                    k=e['choices']['valued']
                    routes=targets(initial)
                    if k not in routes:
                        continue
                    snap=env.get_state()
                    arm=e['arms'][k]
                    buttons=arm['buttons']
                    assert api.football_audit_open(bytes(logfile))==0
                    states=[initial]
                    for age,key in enumerate(buttons):
                        api.football_audit_step(age)
                        raw=env.step(ids[keys[key]])[0][0]
                        states.append(state(raw,12,g['features']))
                    assert state_hash(states[-1])==arm['end']
                    api.football_audit_open(None)
                    contacts=native_contacts(logfile)
                    actor=initial['active'];named=routes[k]['shirt']
                    row=dict(seed=seed,tick=t,actor=actor,named=named,request=k,
                             reached_named=bool(arm['outcomes']['named_'+k]),goal=bool(arm['outcomes']['goals_for']))
                    for i,(age,ms,team,n,fn,kind,target) in enumerate(contacts):
                        if age<0:
                            continue
                        if age>=20 or states[age]['mode']!='normal' or states[age]['score']!=initial['score']:
                            break
                        if (team,n)!=(0,actor):
                            row['other_contact_before_release']=True
                            break
                        physical=FUNCTION[fn]
                        if TOUCH[kind]!='kicked' or physical not in ('short pass','long pass','high pass','shot','header'):
                            continue
                        row.update(physical=physical,release_age=age,native_target=target,
                            heading_changed=held_key(states[age])!=held_key(initial),buttons_through_release=buttons[:age+1])
                        other=next((v for v in contacts[i+1:] if (v[2],v[3])!=(0,actor)
                                    and states[v[0]]['score']==initial['score'] and states[v[0]]['mode']=='normal'),None)
                        if other:
                            row['next_contact']=[other[2],other[3]]
                        break
                    if row['goal']:
                        # These are the game's observed kicks before the first change of score.
                        goal_age=next(i for i,s in enumerate(states) if s['score']!=initial['score'])
                        row['scoring_move']=[[age,team,n,FUNCTION[fn]] for age,ms,team,n,fn,kind,target in contacts
                            if 0<=age<goal_age and (FUNCTION[fn] in ('shot','high pass','short pass','long pass','header') and kind==0)]
                    done.append(row)
                    env.set_state(snap);raw=env.unwrapped.observation()[0]
            finally:
                api.football_audit_open(None)
                env.close()
    save(file,done)
    return done


def main():
    OUT.mkdir(exist_ok=True)
    rows=[]
    for group,blocks in read(CROSS/'design.json')['groups'].items():
        (OUT/group).mkdir(exist_ok=True)
        with ProcessPoolExecutor(2) as pool:
            rows.extend(r for batch in pool.map(record,[(group,i,s) for i,b in enumerate(blocks,1) for s in b]) for r in batch)
    counts=Counter()
    for r in rows:
        exact=r.get('physical')==KICKS[r['request']]
        counts.update(requests=1,recorded_kick=int('physical' in r),matching_kick=int(exact),
            named_control=int(r['reached_named']),goal=int(r['goal']))
        if exact:
            counts['named_control_after_matching_kick']+=r['reached_named']
            counts['named_native_target_after_matching_kick']+=r['named']==r['native_target']
            counts['goals_after_matching_kick']+=r['goal']
            counts['heading_changed_before_matching_kick']+=r['heading_changed']
    save(OUT/'results.json',dict(counts=counts,events=rows))
    print(counts,flush=True)


if __name__=='__main__':
    main()
