"""Test the trained defensive Inkling immediately after a dangerous own-half turnover."""
from collections import Counter
from pathlib import Path
from random import Random
import sys

from bootstrap_support_role import wait
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from first_defender_at_loss import SYSTEM, menus
from match_store import save
from measure_defense_at_home_turnovers import OUT
from phase_controls import prompt_keys
from play_crowded_warning import read
from qualify_coached_delivery import OUT as CHAMPION
from qualify_hard_demonstration_read import OUT as FIRST
from qualify_own_half_outlet_evidence import OUT as SECOND
from replay_hard_game_choices import HORIZON, measures
from replay_outlet_options_on_fresh_games import replay_menus
from sampling_protocol import displayed_keys
from test_counterattack_outlet_context import cached_player

PROBE=OUT/'hosted-first-response'


def openings(game):
    rows=game['decisions']
    items=[]
    for t,r in enumerate(rows[:-HORIZON]):
        menu=menus(rows,t,r['reply'])
        if menu:
            plain,shaped,tag=menu
            assert all(set(displayed_keys(text,prompt_keys(SYSTEM)))==set(tag['options']) for text in (plain,shaped))
            items.append((t,'behind' if tag['behind'] else 'level_or_goal_side',plain,shaped,tag))
    Random(game['seed']+713402).shuffle(items)
    chosen=[]
    for item in items:
        if all(abs(item[0]-other[0])>=HORIZON for other in chosen):
            chosen.append(item)
        if len(chosen)>=3:break
    return sorted(chosen)


def outcomes(states,initial):
    result=measures(states,initial)
    regain=None
    streak=0
    threat=False
    goal=False
    for j,s in enumerate(states,1):
        if s['score'] != initial['score']:
            goal=s['score'][1]>initial['score'][1]
            break
        if s['mode']!='normal':break
        side=s['possession'][0]
        threat |= side==1 and s['ball'][0]<-.7 and abs(s['ball'][1])<.24
        streak=streak+1 if side==0 else 0
        if streak==3:
            regain=j
            break
    result.update(stable_regain_by_2s=regain is not None and regain<=20,
                  stable_regain_by_8s=regain is not None,
                  box_before_regain=threat,goal_before_regain=goal)
    return result


def main():
    PROBE.mkdir(exist_ok=True)
    frozen_json(PROBE/'design.json',dict(
        fixtures=[read(s/'design.json')['screen'] for s in (FIRST,SECOND)],
        method='Compare regular play with the same trained defensive Inkling checkpoint offered the same buttons at an own-half turnover. Vary only the description. Describe the displaced player, relative position, projected touch and goal-side blocking point. Require @ within 5 m of a carrier inside 36 m of goal line and 19 m of the centre, with a clean sheet. Sample up to three nonoverlapping opportunities per fixture using a seeded shuffle. All subsequent play resumes ordinary Inkling decisions. Replay and verify every native state.'))
    result={}
    for label,study in [('development',FIRST),('repeat',SECOND)]:
        cache=cached_player(CHAMPION/'player')
        assert SYSTEM in cache.specialists
        try:
            all_rows=[]
            for i,seeds in enumerate(read(study/'design.json')['screen'],1):
                folder=study/f'screen-{i}'/'current'
                wait(folder/'verified-decisions.json')
                assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
                all_rows.extend(collect([folder/f'match-{s}.json' for s in seeds],label,cache,PROBE,__file__))
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():specialist.db.close()
        totals={}
        for arm in ('usual','basic','valued'):
            c=Counter()
            for r in all_rows:
                k=r['choices'][arm];c.update(r['arms'][k]['outcomes'])
                c['changed']+=k!=r['choices']['usual']
            totals[arm]=c
        result[label]=dict(positions=len(all_rows),arms=totals)
        save(PROBE/'results.json',result);print(label,result[label],flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],PROBE,openings,(SYSTEM,SYSTEM),outcomes)
    else:main()
