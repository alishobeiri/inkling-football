"""Let the same defensive Inkling compare the route to goal with the route to the current carrier."""
from collections import Counter
from math import dist
from pathlib import Path
from random import Random
import sys

from audit_clean_sheet_entries import OUT as DIAG
from bootstrap_support_role import wait
from branch_return_run import collect
from central_carry_cover import menu, starts
from compare_clean_defenses import frozen_json
from delivery_approach import displacement
from hard_defense_rl import SYSTEM
from lead_reception import ahead
from match_store import save
from phase_controls import prompt_keys
from play_crowded_warning import read
from qualify_coached_delivery import OUT as H
from qualify_first_defender_at_loss import OUT as NEW
from qualify_hard_demonstration_read import OUT as OLD
from qualify_own_half_outlet_evidence import OUT as PASS
from replay_first_defender_at_loss import outcomes as defend
from replay_hard_game_choices import HORIZON
from replay_outlet_options_on_fresh_games import replay_menus
from sampling_protocol import displayed_keys
from shot_preparation import metres
from test_counterattack_outlet_context import cached_player

OUT=DIAG/'paired-reactions'


def openings(game):
    rows=game['decisions']
    candidates=[]
    for t,info in starts(rows):
        if t+HORIZON>=len(rows):
            continue
        if pair:=menu(game,t,info,rows[t]['reply']):
            plain,detailed,tag=pair
            assert all(list(displayed_keys(txt,prompt_keys(SYSTEM)))==tag['options'] for txt in (plain,detailed))
            candidates.append((t,'approaching' if info['early'] else 'at_entry',plain,detailed,tag))
    Random(51023+game['seed']).shuffle(candidates)
    chosen=[]
    for e in candidates:
        if all(abs(e[0]-q[0])>=HORIZON for q in chosen):
            chosen.append(e)
        if len(chosen)>=3:
            break
    return sorted(chosen)


def audit(env,snap,s,features,keys,ids,tag):
    from football_loop import state
    actor=tag['actor']
    movement=features['defend_wide_delivery']['approach_model']
    original=tag['original']
    errors=[]
    for key in tag['options']:
        delta=displacement(s,key,6,movement)
        if delta is None:
            continue
        env.set_state(snap)
        for _ in range(6):
            raw=env.step(ids[keys[key]])[0][0]
            z=state(raw,12,features)
            if z['active']!=actor or z['mode']!='normal' or z['possession'][0]==0 or z['score']!=s['score']:
                break
        else:
            expected=ahead(metres(s['ours'][actor]),delta,1)
            errors.append(round(dist(expected,metres(z['ours'][actor])),3))
    audit=dict(endpoint_errors=errors)
    for arm,k in [('switch','w'),('ordinary',original)]:
        env.set_state(snap)
        z=state(env.step(ids[keys[k]])[0][0],12,features)
        audit[arm+'_next_actor']=z['active']
        audit[arm+'_next_goal_side']=metres(z['ours'][z['active']])[0]<=metres(z['theirs'][tag['carrier']])[0]
    return audit


def outcome(states,s):
    r=defend(states,s)
    z=states[5]
    n=z['active']
    carrier=s['possession'][1]
    same=(z['score']==s['score'] and z['possession']==[1,carrier] and z['mode']=='normal')
    r['same_carrier_at_06s']=same
    r['active_goal_side_at_06s']=bool(same and n and z['ours'][n][0]<=z['theirs'][carrier][0])
    return r


def results(rows):
    totals={}
    for arm in ('usual','basic','valued'):
        c=Counter()
        for r in rows:
            k=r['choices'][arm]
            c.update(r['arms'][k]['outcomes'])
            c['different_from_usual']+=k!=r['choices']['usual']
            c['different_from_plain']+=k!=r['choices']['basic']
            c['asked_to_switch']+=k=='w'
        totals[arm]=c
    switches=[r for r in rows if 'w' in r['tag']['options']]
    errors=sorted(v for r in rows for v in r['audit']['endpoint_errors'])
    return dict(positions=len(rows),arms=totals,switch_offered=len(switches),
        correct_switch_shirt=sum(r['tag']['forecast_switch']==r['audit']['switch_next_actor'] for r in switches),
        switch_puts_defender_goal_side=sum(r['audit']['switch_next_goal_side'] for r in switches),
        usual_puts_defender_goal_side=sum(r['audit']['ordinary_next_goal_side'] for r in switches),
        held_endpoints=len(errors),median_endpoint_error_m=errors[len(errors)//2] if errors else None)


def main():
    OUT.mkdir(exist_ok=True)
    groups=[('development',OLD,'screen'),('replication',PASS,'confirmation'),('prospective',NEW,'screen')]
    frozen_json(OUT/'design.json',dict(seeds={name:read(study/'design.json')[stage] for name,study,stage in groups},
        method='Sample up to three disjoint central carries per hard fixture where the active outfielder is '
        'behind the carrier. Read the threat as soon as his velocity points into the area within 1.2 s or at '
        'entry itself. Offer the ordinary button, native headings recovering to the inside or the next touch, '
        'and when available coverage for an open passing runner or a plausible handoff. The two prompts offer '
        'identical buttons to the same defensive Inkling checkpoint. The detailed version names the free runner '
        'and switch target and compares projected distances after 0.6 s. Independently try the switch and each '
        'held movement on the original native state to verify who receives control and where defenders move. '
        'Restore the same snapshot for every arm, change the opening decision once, react for eight seconds '
        'and independently reproduce every state. Results from the last 40 fixtures were not used to design '
        'the prompt or select these positions.'))
    result={}
    for name,study,stage in groups:
        cache=cached_player(H/'player')
        assert SYSTEM in cache.specialists
        try:
            rows=[]
            for j,seeds in enumerate(read(study/'design.json')[stage],1):
                folder=study/f'{stage}-{j}'/'current'
                wait(folder/'verified-decisions.json')
                assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
                rows.extend(collect([folder/f'match-{s}.json' for s in seeds],name,cache,OUT,__file__))
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        result[name]={group:results([r for r in rows if group=='all' or r['kind']==group])
                      for group in ('all','approaching','at_entry')}
        save(OUT/'results.json',result)
        print(name,result[name]['all'],flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,openings,(SYSTEM,SYSTEM),outcome,audit_opening=audit)
    else:
        main()
