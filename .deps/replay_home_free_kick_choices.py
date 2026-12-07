"""Replay hosted choices from an own-half free kick, with or without measured outlet values."""
from collections import Counter
from pathlib import Path
from random import Random
import sys

from bootstrap_support_role import wait
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from home_free_kick import SYSTEM, menu
from match_store import save
from pass_delivery_value import NAMES
from play_crowded_warning import read
from probe_own_half_free_kicks import OUT as FREE, measures
from qualify_coached_delivery import OUT as H
from qualify_hard_demonstration_read import OUT as SEPARATE
from qualify_own_half_outlet_evidence import OUT as PASS
from replay_hard_game_choices import HORIZON
from replay_outlet_options_on_fresh_games import replay_menus
from test_counterattack_outlet_context import cached_player

OUT=FREE/'hosted-restarts'


def openings(game):
    rows=game['decisions']
    cfg=read(FREE/'values.json')
    found=[]
    for tick,r in enumerate(rows[:-HORIZON]):
        if not (offer:=menu(rows,tick,r['reply'],cfg)):
            continue
        text,tag=offer
        intro=text.split('Eight-second estimates',1)[0]
        plain=intro+' | '.join(f'{k}={NAMES[k]}' for k in tag['options'])
        found.append((tick,'own free kick',plain,text,tag))
    Random(389911+game['seed']).shuffle(found)
    chosen=[]
    for entry in found:
        if all(abs(entry[0]-z[0])>=HORIZON for z in chosen):
            chosen.append(entry)
        if len(chosen)==3:
            break
    return sorted(chosen)


def outcomes(states,initial):
    r=measures(states,initial)
    return {k:v for k,v in r.items() if k not in ('release','first_receiver')}


def main():
    OUT.mkdir(exist_ok=True)
    plan=[('ordinary_player',SEPARATE,'screen','current',H/'player'),
          ('outlet_player',PASS,'confirmation','challenger',PASS/'player')]
    frozen_json(OUT/'design.json',dict(fixtures={k:read(s/'design.json')[g] for k,s,g,_,_ in plan},
        method='Replay the same free kick with the normal player and with the actual choices from two menus. Keep '
        'the system and available buttons identical between menus; only the second displays eight-second outcomes '
        'of similar free kicks. Sample up to three disjoint openings per fixture, without using future events. '
        'Use the archived reacting player after the first choice, including the new pass context on its independent '
        'confirmation games. Verify every subsequent native state.'))
    wait(FREE/'values.json')
    result={}
    for label,study,group,arm,profile in plan:
        cache=cached_player(profile)
        try:
            all_events=[]
            for index,seeds in enumerate(read(study/'design.json')[group],1):
                folder=study/f'{group}-{index}'/arm
                wait(folder/'verified-decisions.json')
                assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
                all_events.extend(collect([folder/f'match-{s}.json' for s in seeds],label,cache,OUT,__file__))
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        total={}
        for arm in ('usual','basic','valued'):
            c=Counter()
            for e in all_events:
                k=e['choices'][arm]
                c.update(e['arms'][k]['outcomes'])
                c['changes']+=k!=e['choices']['usual']
            total[arm]=c
        result[label]=dict(positions=len(all_events),arms=total)
        save(OUT/'results.json',result)
        print(label,result[label],flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,openings,(SYSTEM,SYSTEM),outcomes)
    else:
        main()
