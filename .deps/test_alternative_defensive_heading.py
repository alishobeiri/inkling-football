"""Measure what a third physically reachable direction adds to the two demonstrated choices."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from random import Random
import sys

from alternative_defensive_heading import menus
from audit_defensive_demonstrations import OUT as AUDIT
from compare_clean_defenses import frozen_json
from match_store import save
from measure_first_defender_action_values import OUT as VALUES, MATCHES
from phase_controls import prompt_keys
from play_crowded_warning import read
from qualify_inkling import file_hash
from replay_early_midfield_cover import matched_records
from replay_first_defender_at_loss import outcomes
from replay_hard_game_choices import HORIZON
from replay_outlet_options_on_fresh_games import replay_menus
from sampling_protocol import MENU_SUFFIX,displayed_keys

OUT=AUDIT/'a-third-native-direction'


@lru_cache(maxsize=1)
def system():
    return (MATCHES/'screen-1/challenger/player.txt').read_text().removesuffix(MENU_SUFFIX)+MENU_SUFFIX


def cases(game):
    rows=game['decisions'];found=[]
    for t in range(0,len(rows)-HORIZON,4):
        if rows[t]['state']['score'][1]:
            break
        m=menus(game,t,rows[t]['reply'])
        if not m:
            continue
        original,two,three,tag=m
        assert original.removesuffix(MENU_SUFFIX)+MENU_SUFFIX==system()
        assert list(displayed_keys(two,prompt_keys(system())))==tag['options'][:2]
        assert list(displayed_keys(three,prompt_keys(system())))==tag['options']
        found.append((t,'both projected distances improve',two,three,tag))
    Random(128959+game['seed']).shuffle(found)
    keep=[]
    for row in found:
        if all(abs(row[0]-v[0])>=HORIZON for v in keep):
            keep.append(row)
        if len(keep)==2:
            break
    return sorted(keep)


def extra(tag):
    return {'simulator_extra':tag['extra']}


def main():
    OUT.mkdir(exist_ok=True)
    groups={g:read(VALUES/'design.json')[g] for g in ('screen','confirmation','fresh')}
    frozen_json(OUT/'design.json',dict(groups=groups,feature_sha256=file_hash(MATCHES/'player/features.json'),
        method=('Among ordinary two-button recommendations, look for a third native heading at least '
        '1 m closer to both the rival’s projected touch and a goal-side blocking point than the best '
        'displayed distance on each measure at 0.6 s. Require neither distance to worsen at 0.3 s. '
        'Sample up to two disjoint positions per fixture independently of outcomes. Compare the usual '
        'action, Inkling with the two suggested buttons and their projected distances, Inkling with '
        'the third also offered, and a diagnostic branch taking that exact extra button once. All '
        'branches use the same responding policy thereafter. The two prompted arms share the same '
        'weights, system and displayed-button decoder. Verify every subsequent native state. Require '
        'at least five third-button choices on each set and a benefit against both playing references.')))
    results={}
    for group,blocks in groups.items():
        rows=matched_records(group,blocks,OUT,__file__);totals={}
        for arm in ('usual','basic','valued','simulator_extra'):
            c=Counter()
            for r in rows:
                k=r['choices'][arm]
                assert r['choices']['basic']!=r['choices']['simulator_extra']
                c.update(r['arms'][k]['outcomes'])
                c['third_button']+=k==r['choices']['simulator_extra']
                c['changed']+=k!=r['choices']['usual']
            totals[arm]=c
        def improves(a,b):
            return (b['goals_against']<=a['goals_against'] and b['goals_for']-b['goals_against']>=a['goals_for']-a['goals_against']
                and (b['goals_against']<a['goals_against'] or (b['stable_regain_by_8s']>a['stable_regain_by_8s']
                     and b['box_before_regain']<=a['box_before_regain'])))
        b=totals['valued'];passed=b['third_button']>=5 and all(improves(totals[k],b) for k in ('usual','basic'))
        results[group]=dict(positions=len(rows),arms=totals,passed=passed)
        save(OUT/'results.json',results);print(group,results[group],flush=True)
        if not passed:
            break
    save(OUT/'decision.json',dict(advance=len(results)==3 and all(z['passed'] for z in results.values())))


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(system(),system()),outcomes,extra_buttons=extra)
    else:
        main()
