"""Compare closing the carrier and screening his route before he reaches our defensive third."""
from collections import Counter
from pathlib import Path
from random import Random
import sys
from time import sleep

from audit_midfield_recovery_on_long_carries import OUT as REVIEW
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from hard_defense_rl import SYSTEM
from long_carry_screen import openings, menu
from match_store import save
from measure_first_defender_action_values import MATCHES, FRESH
from phase_controls import prompt_keys
from play_crowded_warning import read
from qualify_inkling import file_hash
from replay_first_defender_at_loss import outcomes
from replay_hard_game_choices import HORIZON
from replay_outlet_options_on_fresh_games import replay_menus
from sampling_protocol import displayed_keys
from shot_preparation import metres
from test_counterattack_outlet_context import cached_player

OUT = REVIEW/'paired-first-actions'


def menus(game):
    rows=game['decisions']
    choices=[]
    for t,info in openings(rows):
        if t+HORIZON>=len(rows):
            continue
        pair=menu(game,t,info,rows[t]['reply'])
        if pair:
            plain,detail,tag=pair
            assert all(list(displayed_keys(x,prompt_keys(SYSTEM)))==tag['options'] for x in (plain,detail))
            choices.append((t,info['role'],plain,detail,tag))
    Random(572318+game['seed']).shuffle(choices)
    selected=[]
    for c in choices:
        if all(abs(c[0]-p[0])>=HORIZON for p in selected):
            selected.append(c)
        if len(selected)==2:
            break
    return sorted(selected)


def measure(states,initial):
    result=outcomes(states,initial)
    own=0
    entry=False
    for s in states:
        if s['mode']!='normal' or s['score']!=initial['score']:
            break
        own=own+1 if s['possession'][0]==0 else 0
        if own>=5:
            break
        x,y=metres(s['ball'])
        if s['possession'][0]==1 and x+54.4<=28 and abs(y)<=20:
            entry=True
            break
    return dict(**result,central_entry=entry)


def improves(a,b):
    return (b['changed']>=5 and b['goals_against']<=a['goals_against'] and
            b['goals_for']-b['goals_against']>=a['goals_for']-a['goals_against'] and
            (b['goals_against']<a['goals_against'] or (b['central_entry']<a['central_entry'] and
             b['stable_regain_by_8s']>=a['stable_regain_by_8s'])))


def matched_records(group, blocks, output, script):
    records=[]
    digest=file_hash(MATCHES/'player/features.json')
    cache=cached_player(MATCHES/'player')
    try:
        for i,seeds in enumerate(blocks,1):
            folder=FRESH/f'block-{i}' if group=='fresh' else MATCHES/f'{group}-{i}'/'challenger'
            while not (folder/'verified-decisions.json').exists():
                sleep(10)
            assert file_hash(folder/'features.json')==digest
            assert sorted(v['seed'] for v in read(folder/'verified-decisions.json') if v['verified_decisions']==3001)==seeds
            records.extend(collect([folder/f'match-{seed}.json' for seed in seeds],group,cache,output,script))
    finally:
        cache.db.close()
        for specialist in cache.specialists.values():
            specialist.db.close()
    return records


def arm_totals(records):
    totals={}
    for name in ('usual','basic','valued'):
        a=Counter()
        for r in records:
            key=r['choices'][name]
            a.update(r['arms'][key]['outcomes'])
            a['changed']+=key!=r['choices']['usual']
            a['switched']+=key=='w'
        totals[name]=a
    return totals


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(REVIEW/'design.json')['groups']
    digest=file_hash(MATCHES/'player/features.json')
    frozen_json(OUT/'design.json',dict(groups=groups,feature_sha256=digest,method=(
        'On the first sustained central carry before the box, ask the promoted defender to choose '
        'one button when the lane has no midfield screen and @ is a midfielder or back. Compare '
        'the normal action with the same small menu with and without predicted reach of the '
        'nearest teammate, a supporting midfielder, and @ under each held direction. Include '
        'a switch only when likely to land on a nearer midfield screen, or already the usual '
        'button. Sample up to two disjoint situations per game before observing their outcomes. '
        'Verify eight seconds of reacting play natively. Select one of the two prompts on the '
        'first forty. Require five changed buttons, no extra goals conceded, no worse goal '
        'difference and either fewer conceded goals or fewer central entries with preserved '
        'regains, on each set. The last forty are a prospective check.')))
    results={}
    chosen=None
    for group,blocks in groups.items():
        records=matched_records(group,blocks,OUT,__file__)
        totals=arm_totals(records)
        if group=='screen':
            eligible=[k for k in ('basic','valued') if improves(totals['usual'],totals[k])]
            def preference(k):
                v=totals[k]
                return (-v['goals_against'],v['goals_for']-v['goals_against'],-v['central_entry'],v['stable_regain_by_8s'])
            chosen=max(eligible,key=preference) if eligible else None
            frozen_json(OUT/'selection.json',dict(wording=chosen))
        passed=bool(chosen and improves(totals['usual'],totals[chosen]))
        results[group]=dict(positions=len(records),arms=totals,chosen=chosen,passed=passed)
        save(OUT/'results.json',results)
        print(group,results[group],flush=True)
        if not passed:
            break
    frozen_json(OUT/'decision.json',dict(wording=chosen,advance=len(results)==3 and all(r['passed'] for r in results.values())))


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,menus,(SYSTEM,SYSTEM),measure)
    else:
        main()
