"""Show how often an own-half restart stays safe after the receiver's first touch."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys

from compare_clean_defenses import frozen_json
from home_free_kick import METRICS, SYSTEM, estimates, taker
from match_store import save
from measure_first_defender_action_values import MATCHES, OUT as BUTTON_VALUES
from pass_delivery_value import BUTTONS, NAMES
from play_crowded_warning import read
from probe_own_half_free_kicks import OUT as FREE
from qualify_coached_delivery import OUT as TRAIN
from qualify_inkling import file_hash
from replay_early_midfield_cover import matched_records
from replay_home_free_kick_choices import openings, outcomes
from replay_outlet_options_on_fresh_games import replay_menus

OUT=MATCHES/'possession-after-a-free-kick'


def build_model():
    cfg=read(FREE/'values.json')
    original=[]; joint=[]; seeds=set()
    for path in sorted(TRAIN.glob('screen-*/challenger/match-*.json')):
        seeds.add(int(path.stem[6:]))
        for r in read(FREE/'screen'/path.name):
            by_button=[r['arms'][k] for k in BUTTONS]
            original.append([[o[m] for m in METRICS] for o in by_button])
            joint.append([[int(o['secured']),int(o['secured'] and o['own_half_loss']),
                          o['our_possession_ticks']/10] for o in by_button])
    assert original==cfg['outcomes'] and len(original)==len(cfg['x']) and len(seeds)==40
    return dict(cfg,outcomes=joint),seeds


@lru_cache(maxsize=1)
def model():
    return read(OUT/'outlet-model.json')


def cases(game):
    rows=game['decisions'];found=[]
    for tick,kind,_,baseline,tag in openings(game):
        info=taker(rows,tick)
        values=estimates(rows[tick]['state'],info,model())
        parts=[]
        for key in tag['options']:
            secure,joint,seconds=values[BUTTONS.index(key)]
            conditional=f'{joint/secure:.0%}' if secure else 'unknown'
            parts.append(f'{key}={NAMES[key]}. Teammate settles it {secure:.0%}. '
                         f'After settling it, lose it in our half {conditional}. Our possession {seconds:.1f} s')
        extra=(f"Our free kick. @ #{info['actor']} is {info['depth']:.0f} m from our goal line. "
               f"Nearest opponent {info['nearest_rival']:.0f} m. Eight-second estimates from similar restarts. "
               +' | '.join(parts))
        found.append((tick,kind,baseline,extra,tag))
    return found


def result(states,initial):
    z=outcomes(states,initial)
    return dict(z,secured_without_home_turnover=int(z['secured'] and not z['own_half_loss']),
                home_turnover_after_control=int(z['secured'] and z['own_half_loss']))


def improves(a,b):
    return (b['goals_against']<=a['goals_against'] and b['goals_for']-b['goals_against']>=a['goals_for']-a['goals_against']
            and b['own_half_loss']<=a['own_half_loss'] and b['secured_without_home_turnover']>=a['secured_without_home_turnover']
            and (b['goals_against']<a['goals_against'] or b['own_half_loss']<a['own_half_loss']
                 or b['secured_without_home_turnover']>a['secured_without_home_turnover']))


def main():
    OUT.mkdir(exist_ok=True)
    cfg,seeds=build_model()
    groups={k:v for k,v in read(BUTTON_VALUES/'design.json').items() if k in ('screen','confirmation','fresh')}
    assert not seeds.intersection(s for bs in groups.values() for b in bs for s in b)
    frozen_json(OUT/'outlet-model.json',cfg)
    frozen_json(OUT/'design.json',dict(groups=groups,training_seeds=sorted(seeds),
        feature_sha256=file_hash(MATCHES/'player/features.json'),method=(
        'Compare usual play, the existing empirical pass menu, and the same offered kicks with how often '
        'an own-half turnover follows a settled reception and expected seconds in possession. The estimate '
        'uses the older fixed-follow-up kick dataset, and all held action evaluations use reacting Inkling. '
        'Do not assume the engine picked a named intended receiver. Choose one menu on the first forty. '
        'Require at least five different choices, no additional goals conceded or own-half losses, no '
        'worse goal difference, and preserved settled receptions without a home turnover, with a strict '
        'improvement in goals against, own-half losses or safe receptions. Recheck on two separate forties.')))
    report={};chosen=None
    for group,blocks in groups.items():
        events=matched_records(group,blocks,OUT,__file__)
        totals={}
        for name in ('usual','basic','valued'):
            c=Counter()
            for r in events:
                k=r['choices'][name]
                c.update(r['arms'][k]['outcomes'])
                c['changes']+=k!=r['choices']['usual']
            totals[name]=c
        if group=='screen':
            eligible=[k for k in ('basic','valued') if totals[k]['changes']>=5 and improves(totals['usual'],totals[k])]
            chosen=max(eligible,key=lambda k:(-totals[k]['goals_against'],totals[k]['goals_for'],
                -totals[k]['own_half_loss'],totals[k]['secured_without_home_turnover'])) if eligible else None
            frozen_json(OUT/'chosen.json',dict(menu=chosen))
        passed=bool(chosen and totals[chosen]['changes']>=5 and improves(totals['usual'],totals[chosen]))
        report[group]=dict(positions=len(events),arms=totals,menu=chosen,passed=passed)
        save(OUT/'results.json',report)
        print(group,report[group],flush=True)
        if not passed:
            break
    save(OUT/'decision.json',dict(menu=chosen,advance=len(report)==3 and all(v['passed'] for v in report.values())))


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(SYSTEM,SYSTEM),result)
    else:
        main()
