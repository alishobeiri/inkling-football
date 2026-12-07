"""Measure every available first-turnover button from the same verified hard-match state."""
from collections import Counter
from pathlib import Path
from random import Random
from time import sleep
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from first_defender_at_loss import menus
from match_store import save
from play_crowded_warning import read
from qualify_first_defender_at_loss import OUT as MATCHES
from qualify_inkling import file_hash
from replay_first_defender_at_loss import outcomes
from replay_hard_game_choices import HORIZON
from replay_outlet_options_on_fresh_games import replay_menus
from test_counterattack_outlet_context import cached_player
from verify_new_defender_on_unseen_hard_games import OUT as FRESH

OUT=MATCHES/'paired-values-for-every-offered-button'


def openings(game):
    rows=game['decisions']
    found=[]
    for t,r in enumerate(rows[:-HORIZON]):
        if not (tag:=r.get('first_defender_at_loss')):
            continue
        plain,shaped,rebuilt=menus(rows,t,tag['original'])
        assert tag==rebuilt and r['reply'] in tag['options']
        found.append((t,'first turnover response',plain,shaped,tag))
    Random(390175+game['seed']).shuffle(found)
    used=[]
    for item in found:
        if all(abs(item[0]-p[0])>=HORIZON for p in used):
            used.append(item)
        if len(used)==3:
            break
    return sorted(used)


def all_buttons(tag):
    return {f'button_{k}':k for k in tag['options']}


def counts(records):
    report=Counter()
    for r in records:
        base=r['arms'][r['choices']['usual']]['outcomes']
        choices=[a['outcomes'] for a in r['arms'].values()]
        assert len(choices)==len(r['choices'])-1
        report.update(positions=1,distinct_buttons=len(choices),usual_concessions=base['goals_against'],
            different_concession_result=len({a['goals_against'] for a in choices})>1,
            usual_goal_preventable_by_at_least_one_offered_button=any(a['goals_against']<base['goals_against'] for a in choices),
            different_regain_result=len({a['stable_regain_by_8s'] for a in choices})>1,
            usual_regain=base['stable_regain_by_8s'])
    return report


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'completed.json').is_file():
        return
    groups=read(MATCHES/'design.json')
    fresh=read(FRESH/'design.json')
    frozen_json(OUT/'design.json',dict(screen=groups['screen'],confirmation=groups['confirmation'],fresh=fresh['seeds'],
        feature_sha256=file_hash(MATCHES/'player/features.json'),method=(
        'Sample up to three nonoverlapping genuine first-defender menus per fixture without using the future '
        'score or chosen button. Restore the native state and play each displayed button once, including '
        'the recorded Inkling response. All subsequent decisions use the exact same full, reacting '
        'first-defender player. Independently replay each 8 s branch, check the ordinary continuation '
        'against the archived game and compare concessions, box entries and stable regains. Training, '
        'tuning and the prospective reliability fixtures are disjoint. The hindsight best action only '
        'measures available improvement and cannot serve as a match result.')))
    summaries={}
    for name,blocks in [('screen',groups['screen']),('confirmation',groups['confirmation']),('fresh',fresh['seeds'])]:
        if name=='fresh':
            while not (MATCHES/'decision.json').exists():
                sleep(12)
            if not read(MATCHES/'decision.json')['qualified']:
                break
        records=[]
        cache=cached_player(MATCHES/'player')
        try:
            for j,seeds in enumerate(blocks,1):
                folder=FRESH/f'block-{j}' if name=='fresh' else MATCHES/f'{name}-{j}'/'challenger'
                while not (folder/'verified-decisions.json').is_file():
                    sleep(12)
                assert file_hash(folder/'features.json')==file_hash(MATCHES/'player/features.json')
                assert sorted(v['seed'] for v in read(folder/'verified-decisions.json') if v['verified_decisions']==3001)==seeds
                records.extend(collect([folder/f'match-{s}.json' for s in seeds],name,cache,OUT,__file__))
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        summaries[name]=counts(records)
        save(OUT/'returns.json',summaries)
        print(name,summaries[name],flush=True)
    save(OUT/'completed.json',dict(groups=list(summaries)))


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,openings,None,outcomes,diagnostic_buttons=all_buttons)
    else:
        main()
