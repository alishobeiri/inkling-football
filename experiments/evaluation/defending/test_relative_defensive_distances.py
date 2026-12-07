"""Tell Inkling only which of the two moves gives a measurable advantage to the carrier or cover."""
from collections import Counter
from pathlib import Path
from time import sleep
import sys

import numpy as np

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from match_store import save
from measure_one_button_defender_positions import OUT as POSITIONS, projection, gaps
from play_crowded_warning import read
from qualify_central_runner_cross import OUT as ATTACK
from qualify_inkling import file_hash
from replay_first_defender_at_loss import outcomes
from replay_outlet_options_on_fresh_games import replay_menus
from show_paired_outcomes_for_defensive_buttons import METRICS
from test_counterattack_outlet_context import cached_player
from test_one_button_defender_forecast import assess, forecast_texts
from test_unranked_defender_options import OUT as NEUTRAL, SYSTEM, cases, both_buttons

OUT=POSITIONS/'only-relative-distances'


def geometry(group,weights):
    rows=[r for f in (POSITIONS/group).glob('match-*.json') for r in read(f)]
    errors=[]
    correct=0
    claims=0
    for r in rows:
        moves=list(r['moves'].values())
        pos,rival=projection(r,weights)
        def change(values):
            return values[0]-values[1]
        actual=change([gaps(m['actual'],m['rival']) for m in moves])
        held=change([gaps(m['held'],r['rival_inertia']) for m in moves])
        single=change([gaps(p,rival) for p in pos.values()])
        errors.append([np.abs(actual).mean(),np.abs(held-actual).mean(),np.abs(single-actual).mean()])
        claimed=np.abs(single)>=.5
        correct+=int(((np.sign(single)*actual>=.1)&claimed).sum())
        claims+=int(claimed.sum())
    zero,held,single=np.mean(errors,axis=0)
    return dict(pairs=len(rows),metre_error=dict(zero=zero,held=held,single=single),claims=claims,
                correct_by_at_least_10cm=correct,passed=bool(single<min(zero,held) and claims>=30 and correct>=.70*claims))


def prospective_cases(game):
    weights=read(POSITIONS/'development-fit.json')
    for t,kind,a,b,tag in cases(game):
        one,two=forecast_texts(game,t,[a,b],tag,weights,relative=True)
        yield t,kind,one,two,tag


def independent(blocks):
    # Also sample the original two orderings on these new positions for a direct comparator.
    totals={k:Counter() for k in ('usual','held','single')}
    changes=positions=0
    for i,seeds in enumerate(blocks,1):
        source=ATTACK/f'screen-{i}'/'current'
        proof=read(source/'verified-decisions.json')
        assert sorted(r['seed'] for r in proof if r['verified_decisions']==3001)==seeds
        assert file_hash(source/'features.json')==read(NEUTRAL/'design.json')['features']
        cache=cached_player(source)
        label=f'new-forty-{i}'
        (OUT/label).mkdir(exist_ok=True)
        try:
            paths=[source/f'match-{seed}.json' for seed in seeds]
            rows=collect(paths,label,cache,OUT,__file__)
            from match_store import load_match
            from test_unranked_defender_options import case
            by_seed={}
            for r in rows:
                by_seed.setdefault(r['seed'],[]).append(r)
            for path in paths:
                seed=int(path.stem[6:])
                if seed not in by_seed:
                    continue
                g=load_match(path)
                for r in by_seed[seed]:
                    _,_,a,b,_=case(g,r['tick'])
                    held=[cache.choose(q,SYSTEM) for q in (a,b)]
                    p=r['choices']
                    picked=dict(usual=p['usual'],held=held[0] if held[0]==held[1] else p['usual'],
                                single=p['basic'] if p['basic']==p['valued'] else p['usual'])
                    changes+=picked['single']!=picked['held']
                    positions+=1
                    for k,c in totals.items():
                        c.update({m:r['arms'][picked[k]]['outcomes'][m] for m in METRICS})
        finally:
            cache.db.close()
            for v in cache.specialists.values():
                v.db.close()
    a,b=totals['held'],totals['single']
    safe=all(b['goals_against']<=x['goals_against'] and
             b['goals_for']-b['goals_against']>=x['goals_for']-x['goals_against'] for x in (a,totals['usual']))
    return dict(positions=positions,changed=changes,totals=totals,passed=bool(changes>=5 and safe and (
                b['goals_against']<a['goals_against'] or
                (b['stable_regain_by_8s']>a['stable_regain_by_8s'] and b['their_box_entry']<=a['their_box_entry']))))


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(POSITIONS/'design.json')['groups']
    new=read(ATTACK/'design.json')['screen']
    used={s for b in groups.values() for seeds in b for s in seeds}
    assert not used.intersection(s for seeds in new for s in seeds)
    frozen_json(OUT/'design.json',dict(groups=groups,independent=new,method=(
        'A separate comparative forecast chosen after inspecting development and first held geometry. '
        'Keep the two actions and both display orders unchanged. Say similar when the distance advantage '
        'is under 0.5 m, otherwise give its size and direction. Require paired distance MAE below both held '
        'movement and zero effect, plus at least 70% of 30 or more stated advantages observed at >=0.1 m '
        'in both held sets. Measure both hosted orderings with the existing eight-second replay criteria '
        'on both sets. Only if both pass, repeat on forty separate full-game seeds reserved here using '
        'the same up-to-two situations per fixture and independently native-replayed actions.')))
    while not (POSITIONS/'decision.json').exists():
        sleep(4)
    w=read(POSITIONS/'development-fit.json')
    geo={k:geometry(k,w) for k in ('screen','confirmation','fresh')}
    save(OUT/'geometry.json',geo)
    if not all(geo[k]['passed'] for k in ('confirmation','fresh')):
        save(OUT/'decision.json',dict(advance=False,reason='Relative geometry did not verify on both held sets.'))
        print('Relative geometry did not meet the declared thresholds.',geo,flush=True)
        return
    report={}
    for group in ('confirmation','fresh'):
        report[group]=assess(group,groups[group],w,OUT,relative=True)
        save(OUT/'results.json',report)
        print(group,report[group],flush=True)
    if all(v['passed'] for v in report.values()):
        report['new_forty']=independent(new)
        save(OUT/'results.json',report)
        print('new forty',report['new_forty'],flush=True)
    save(OUT/'decision.json',dict(advance=len(report)==3 and all(v['passed'] for v in report.values())))


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,prospective_cases,(SYSTEM,SYSTEM),outcomes,
                     extra_buttons=both_buttons)
    else:
        main()
