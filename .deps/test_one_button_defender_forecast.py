"""Show where two defenders are forecast to be after one tap and subsequent reacting play."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import dist

from compare_clean_defenses import frozen_json
from delivery_approach import displacement
from lead_reception import ahead, unit
from match_store import load_match, save
from measure_first_defender_action_values import FRESH, MATCHES
from measure_one_button_defender_positions import OUT as POSITIONS, projection
from phase_controls import prompt_keys
from play_crowded_warning import read
from player_context import KEY_TO_ACTION
from sampling_protocol import displayed_keys
from short_pass_projection import projected
from shot_preparation import metres
from show_paired_outcomes_for_defensive_buttons import METRICS
from test_counterattack_outlet_context import cached_player
from test_unranked_defender_options import OUT as ORIGINAL, SYSTEM, case

OUT=POSITIONS/'hosted-choices'


def forecast_texts(game,tick,old,tag,weights,relative=False):
    s=game['decisions'][tick]['state']
    n=s['active']
    rival=s['possession'][1]
    model=game['features']['defend_wide_delivery']['approach_model']
    me=metres(s['ours'][n])
    moves={k:dict(held=ahead(me,displacement(s,k,6,model),1)) for k in tag['options']}
    position,carrier=projection(dict(inertia=projected(s,'ours',n,6),rival=metres(s['theirs'][rival]),
                                     rival_inertia=projected(s,'theirs',rival,6),moves=moves),weights)
    block=ahead(carrier,unit(-54.4-carrier[0],-carrier[1]),3)
    header,sep,_=old[0].partition('Estimated distances if held for 0.6 s. ')
    assert sep and old[1].startswith(header+sep)
    if relative:
        header+=(f'One button now, then play continues. Compare our #{n} after 0.6 s. '
                 f'Cover means the spot 3 m between their #{rival} and our goal. ')
    else:
        header+=(f'Press one button now. Play continues. Expected distances 0.6 s later from our #{n} '
                 f'to their #{rival} and to the position 3 m goal-side of him. ')
    options={}
    for k,p in position.items():
        action='keep current movement' if k=='5' else KEY_TO_ACTION[k].replace('_',' ')
        if relative:
            other=next(pos for button,pos in position.items() if button!=k)
            labels=[]
            for target,name in [(carrier,'carrier'),(block,'cover')]:
                gain=dist(other,target)-dist(p,target)
                if abs(gain)<.5:
                    labels.append(f'similar distance to {name}')
                else:
                    direction='closer to' if gain>0 else 'farther from'
                    labels.append(f'about {abs(gain):.1f} m {direction} {name}')
            options[k]=f'{k}={action}, '+', '.join(labels)+' versus the other move'
        else:
            options[k]=f'{k}={action}, {dist(p,carrier):.1f} m to their player, {dist(p,block):.1f} m to goal-side cover'
    orders=[list(displayed_keys(text,prompt_keys(SYSTEM))) for text in old]
    texts=[header+' | '.join(options[k] for k in order) for order in orders]
    assert [list(displayed_keys(text,prompt_keys(SYSTEM))) for text in texts]==orders
    return texts


def assess(group,blocks,weights,output=OUT,relative=False):
    cache=cached_player(MATCHES/'player')
    folder=output/group
    folder.mkdir(exist_ok=True)
    def fixture(job):
        i,seed=job
        dest=folder/f'seed-{seed}.json'
        if dest.is_file():
            return read(dest)
        source=FRESH/f'block-{i}' if group=='fresh' else MATCHES/f'{group}-{i}'/'challenger'
        records=read(ORIGINAL/group/f'seed-{seed}.json')['records']
        results=[]
        if records:
            g=load_match(source/f'match-{seed}.json')
            for row in records:
                tick=row['tick']
                _,_,a,b,tag=case(g,tick)
                briefs=forecast_texts(g,tick,[a,b],tag,weights,relative)
                votes=[cache.choose(q,SYSTEM) for q in briefs]
                assert all(k in row['arms'] for k in votes)
                p=row['choices']
                chosen=dict(usual=p['usual'],held=p['basic'] if p['basic']==p['valued'] else p['usual'],
                            single=votes[0] if votes[0]==votes[1] else p['usual'])
                results.append(dict(tick=tick,choices=chosen,votes=votes,briefs=briefs,
                                    outcomes={k:{m:row['arms'][button]['outcomes'][m] for m in METRICS}
                                              for k,button in chosen.items()}))
        frozen_json(dest,results)
        return results
    try:
        jobs=[(i,s) for i,block in enumerate(blocks,1) for s in block]
        with ThreadPoolExecutor(4) as pool:
            rows=[r for items in pool.map(fixture,jobs) for r in items]
    finally:
        cache.db.close()
        for specialist in cache.specialists.values():
            specialist.db.close()
    totals={k:Counter() for k in ('usual','held','single')}
    for row in rows:
        for k,c in totals.items():
            c.update(row['outcomes'][k])
    changed=sum(row['choices']['single']!=row['choices']['held'] for row in rows)
    a,b=totals['held'],totals['single']
    safe=all(b['goals_against']<=x['goals_against'] and
             b['goals_for']-b['goals_against']>=x['goals_for']-x['goals_against']
             for x in (a,totals['usual']))
    return dict(positions=len(rows),changed=changed,totals=totals,passed=bool(changed>=5 and safe and
                (b['goals_against']<a['goals_against'] or
                 (b['stable_regain_by_8s']>a['stable_regain_by_8s'] and b['their_box_entry']<=a['their_box_entry']))))


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(POSITIONS/'design.json')['groups']
    frozen_json(OUT/'design.json',dict(groups={k:groups[k] for k in ('confirmation','fresh')},method=(
        'Same two moves, in both orders. Compare normal play, the held-movement prompt, and one-button forecasts '
        'fitted on different games. Pick a new action only on agreement. Use archived independently replayed '
        'eight-second outcomes for each button. Check both held groups. Require at least five differences from '
        'held-movement choices, no worse goal difference or goals conceded versus either reference, plus fewer '
        'concessions or more stable regains without more box entries than the held-movement prompt on each set.')))
    if not read(POSITIONS/'decision.json')['use_for_prompt']:
        save(OUT/'decision.json',dict(advance=False,reason='Position estimates failed their held tests.'))
        return
    result={}
    for group in ('confirmation','fresh'):
        result[group]=assess(group,groups[group],read(POSITIONS/'development-fit.json'))
        save(OUT/'results.json',result)
        print(group,result[group],flush=True)
    save(OUT/'decision.json',dict(advance=all(v['passed'] for v in result.values())))


if __name__=='__main__':
    main()
