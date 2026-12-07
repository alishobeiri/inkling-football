"""Does reading the defensive situation still help Inkling after it has already conceded?"""
from collections import Counter
from math import dist
from pathlib import Path
from random import Random
import sys

from compare_clean_defenses import frozen_json
from defensive_demonstration_context import SCOUT
from match_store import save
from measure_first_defender_action_values import MATCHES
from play_crowded_warning import read
from player_context import messages_at
from qualify_inkling import file_hash
from replay_early_midfield_cover import matched_records
from replay_first_defender_at_loss import outcomes
from replay_hard_game_choices import HORIZON
from replay_outlet_options_on_fresh_games import replay_menus
from shot_preparation import metres
from test_unranked_defender_options import OUT as PREVIOUS
from unranked_defender_options import SYSTEM,briefs

OUT=PREVIOUS/'protect-the-next-goal-after-conceding'


def opportunity(game,t):
    row=game['decisions'][t]
    s=row['state']
    side,carrier=s['possession']
    if not s['score'][1] or s['mode']!='normal' or side!=1 or carrier<=0 or not s['active']:
        return
    ball=metres(s['theirs'][carrier])
    if not (0<ball[0]+54.4<=45 and abs(ball[1])<=26 and dist(metres(s['ours'][s['active']]),ball)<=18):
        return
    source=messages_at(game,t)
    text=source[1]['content']
    match=SCOUT.fullmatch(text)
    if not match:
        return
    strength,one,two=match.groups()
    if row['reply'] not in (one,two):
        return
    tag=dict(original=row['reply'],options=[one,two],strength=strength,source=text)
    pair=briefs(game,t,tag)
    if pair:
        return t,'after conceding',*pair,tag


def cases(game):
    rows=game['decisions']
    ticks=list(range(0,len(rows)-HORIZON,8))
    Random(223713+game['seed']).shuffle(ticks)
    chosen=[]
    for t in ticks:
        if all(abs(t-v[0])>=HORIZON for v in chosen) and (v:=opportunity(game,t)):
            chosen.append(v)
        if len(chosen)==2:
            break
    return sorted(chosen)


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(PREVIOUS/'design.json')['groups']
    frozen_json(OUT/'design.json',dict(groups=groups,feature_sha256=file_hash(MATCHES/'player/features.json'),
        method=('After the opponent has scored at least once, present the same two available moves, '
        'same spacing, information, both orders and consensus fallback as before the first goal. '
        'Use the truthful current score in the game and the ordinary player as continuation. Choose '
        'up to two separated situations per fixture uniformly from eligible every-eighth-tick observations. '
        'Require four changed actions, no additional goals against, preserved goals for and goal difference, '
        'and either fewer concessions or more stable regains without more box entries in all three groups. '
        'This variant can help preserve wins after a concession. It cannot change which games are clean.')))
    results={}
    for group,blocks in groups.items():
        records=matched_records(group,blocks,OUT,__file__)
        totals={k:Counter() for k in ('usual','consensus')}
        changed=0
        for r in records:
            p=r['choices']
            b=p['basic'] if p['basic']==p['valued'] else p['usual']
            changed+=b!=p['usual']
            for k,button in [('usual',p['usual']),('consensus',b)]:
                totals[k].update(r['arms'][button]['outcomes'])
        a,b=totals.values()
        passed=bool(changed>=4 and b['goals_against']<=a['goals_against'] and b['goals_for']>=a['goals_for']
                    and (b['goals_against']<a['goals_against'] or
                    (b['stable_regain_by_8s']>a['stable_regain_by_8s'] and b['their_box_entry']<=a['their_box_entry'])))
        results[group]=dict(positions=len(records),changed=changed,totals=totals,passed=passed)
        save(OUT/'results.json',results)
        print(group,len(records),changed,a['goals_against'],b['goals_against'],passed,flush=True)
        if not passed:
            break
    save(OUT/'decision.json',dict(advance=len(results)==3 and all(v['passed'] for v in results.values())))


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(SYSTEM,SYSTEM),outcomes)
    else:
        main()
