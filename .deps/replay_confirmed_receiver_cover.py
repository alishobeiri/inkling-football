"""Test goal-mouth coverage after an actual opponent-to-opponent receipt."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
import sys

from audit_failures_shared_by_both_defenders import OUT as SHARED
from compare_clean_defenses import frozen_json
from confirmed_receiver_cover import menu,receipt
from hard_defense_rl import SYSTEM
from match_store import load_match,save
from measure_first_defender_action_values import FRESH,MATCHES,OUT as BUTTONS
from phase_controls import prompt_keys
from play_crowded_warning import read
from qualify_inkling import file_hash
from replay_first_defender_at_loss import outcomes
from replay_hard_game_choices import HORIZON
from replay_outlet_options_on_fresh_games import replay_menus
from replay_turnover_followthrough import qualify_groups
from sampling_protocol import displayed_keys
from shot_preparation import metres

OUT=SHARED/'cover-the-confirmed-receiver'


def all_menus(game):
    rows=game['decisions']
    for t,r in enumerate(rows):
        if r['state']['score'][1]:
            break
        tag=receipt(rows,t)
        if tag and (m:=menu(game,t,tag,r['reply'])):
            a,b,info=m
            assert all(list(displayed_keys(text,prompt_keys(SYSTEM)))==info['options'] for text in (a,b))
            yield t,'confirmed receiver',a,b,info


def cases(game):
    eligible=[m for m in all_menus(game) if m[0]+HORIZON<len(game['decisions'])]
    Random(918553+game['seed']).shuffle(eligible)
    used=[]
    for m in eligible:
        if all(abs(m[0]-p[0])>=HORIZON for p in used):
            used.append(m)
        if len(used)==3:
            break
    return sorted(used)


def audit(job):
    path,c=job
    g=load_match(path)
    pool={x[0]:x[-1] for x in all_menus(g)}
    r=Counter(matches=1,eligible_receipts=len(pool))
    target=c.get('last_opponent')
    if not target or not target['previous_owner'] or target['previous_owner'][0]!=1:
        return r
    r['final_carrier_had_received']=1
    t=target['first_owned_tick']
    info=pool.get(t)
    if not info:
        return r
    r['eligible_on_that_receipt']=1
    goal=c['first_goal']
    rows=g['decisions']
    if goal<2 or rows[goal-2]['state']['mode']!='normal':
        return r
    a,b=(metres(rows[i]['state']['ball']) for i in (goal-2,goal-1))
    if b[0]>=a[0]-.15:
        return r
    fraction=(-54.4-a[0])/(b[0]-a[0])
    where=a[1]+fraction*(b[1]-a[1])
    if not 0<=fraction<=2 or abs(where)>3.95 or abs(where)<.25:
        return r
    if abs(info['upper_min']-info['lower_min'])<.4:
        return r
    r['clear_projected_goal_side_and_crossing']=1
    r['entered_less_covered_half']=int((where<0)==(info['upper_min']>info['lower_min']))
    return r


def main():
    OUT.mkdir(exist_ok=True)
    plan=read(BUTTONS/'design.json')
    groups={k:plan[k] for k in ('screen','confirmation','fresh')}
    frozen_json(OUT/'design.json',dict(groups=groups,feature_sha256=file_hash(MATCHES/'player/features.json'),
        method=('Trigger only when the new receiver is observable, after an opponent-to-opponent pass '
        'of at least 3 m with a gap of at most 3.5 s and no change of team or restart in between. '
        'Require a clean sheet, within 34 m of the goal line and 18 m of the middle, and an outfielder '
        'within 22 m. Offer the usual action and reachable movement toward the touch, centre shot '
        'line and each half of goal. Compare identical buttons with a plain description versus '
        'distances from each shot path to the keeper and other outfielders and @’s reachable blocks. '
        'Randomly sample up to three disjoint entries per match before outcomes. After one button '
        'resume the same promoted full policy and verify every native state for 8 s. Require five '
        'changes, no extra concessions, no worse goal difference, and fewer goals against or more '
        'stable regains without additional box entries on each of three separate groups. The '
        'goal-side audit uses only scored goals, measures visibility, and does not train a shot predictor.')))
    if not (OUT/'coverage.json').exists():
        previous={c['seed']:c for c in read(SHARED/'cases.json')}
        jobs=[]
        for group,blocks in groups.items():
            for i,seeds in enumerate(blocks,1):
                folder=FRESH/f'block-{i}' if group=='fresh' else MATCHES/f'{group}-{i}'/'challenger'
                jobs.extend((folder/f'match-{s}.json',previous[s]) for s in seeds)
        counts=Counter()
        with ProcessPoolExecutor(2) as pool:
            for row in pool.map(audit,jobs):
                counts.update(row)
        save(OUT/'coverage.json',dict(counts))
        print('Receipt coverage',counts,flush=True)
    qualify_groups(OUT,__file__,groups)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(SYSTEM,SYSTEM),outcomes)
    else:
        main()
