"""Ask Inkling about the same two buttons with comparable pass and carry risk."""
from collections import Counter
from pathlib import Path
from random import Random
import sys

from bootstrap_support_role import wait
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from hard_demonstration_read import SYSTEM, briefing
from learn_settled_outlet_risk import OUT as FIT
from match_store import save
from offside_attempt import initial_request
from outlet_security import compare_options, outcomes
from phase_controls import prompt_keys
from play_crowded_warning import read
from qualify_coached_delivery import OUT as H
from qualify_hard_demonstration_read import OUT as ARCHIVE
from qualify_own_half_outlet_evidence import OUT as PASS
from replay_hard_game_choices import HORIZON, measures
from replay_outlet_options_on_fresh_games import replay_menus
from sampling_protocol import displayed_keys
from test_counterattack_outlet_context import cached_player

OUT=FIT/'paired-hosted-decisions'


def openings(game):
    model=read(FIT/'model.json')
    cfg=read(PASS/'design.json')['context']
    rows=game['decisions']
    candidate=dict(game,features=dict(game['features'],hard_game_read=cfg))
    available=[]
    for t in range(0,len(rows)-HORIZON,cfg['interval']):
        s=rows[t]['state']
        if not s['active'] or s['ball'][0]>=0 or not initial_request(rows,t):
            continue
        if not (pair:=briefing(candidate,t,rows[t]['reply'])):
            continue
        text,tag=pair
        if not (new:=compare_options(text,s,tag,model)):
            continue
        assert list(displayed_keys(new,prompt_keys(SYSTEM)))==tag['options']
        available.append((t,'fresh outlet',text,new,tag))
    Random(83122+game['seed']).shuffle(available)
    chosen=[]
    for item in available:
        if all(abs(item[0]-v[0])>=HORIZON for v in chosen):
            chosen.append(item)
        if len(chosen)==3:
            break
    return sorted(chosen)


def outcome(states,s):
    return dict(**outcomes(states,s),**measures(states,s))


def main():
    OUT.mkdir(exist_ok=True)
    groups=[('first',ARCHIVE,'screen'),('repeat',PASS,'confirmation')]
    frozen_json(OUT/'design.json',dict(fixtures={k:read(study/'design.json')[g] for k,study,g in groups},
        method='Replay up to three nonoverlapping fresh own-half choices from each verified hard fixture. '
        'Hold the actual options, order, usual-choice label, conditional receiver names and checkpoint fixed. '
        'Compare the original five-second pass-only forecast with symmetric settled-loss, controlled progress '
        'and teammate control for both buttons. After that choice return to the same reacting reference '
        'player for eight seconds, then rerun the native controls to verify every state.'))
    wait(FIT/'model.json')
    all_results={}
    for group,study,stage in groups:
        cache=cached_player(H/'player')
        try:
            records=[]
            for j,seeds in enumerate(read(study/'design.json')[stage],1):
                folder=study/f'{stage}-{j}'/'current'
                wait(folder/'verified-decisions.json')
                assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
                records.extend(collect([folder/f'match-{seed}.json' for seed in seeds],group,cache,OUT,__file__))
        finally:
            cache.db.close()
            for db in cache.specialists.values():
                db.db.close()
        counts={}
        for key in ('usual','basic','valued'):
            c=Counter()
            for r in records:
                picked=r['choices'][key]
                c.update(r['arms'][picked]['outcomes'])
                c['different_from_pass_only']+=picked!=r['choices']['basic']
            counts[key]=c
        all_results[group]=dict(positions=len(records),arms=counts)
        save(OUT/'results.json',all_results)
        print(group,all_results[group],flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,openings,(SYSTEM,SYSTEM),outcome)
    else:
        main()
