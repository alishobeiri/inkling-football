"""Ask immediately when a new opposing carrier is within tackling distance between scheduled prompts."""
from collections import Counter
from math import dist
from pathlib import Path
from random import Random
import sys
from time import sleep

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from match_store import save
from play_crowded_warning import read
from qualify_unranked_defender_options import OUT as STUDY
from qualify_inkling import file_hash
from replay_first_defender_at_loss import outcomes
from replay_hard_game_choices import HORIZON
from replay_outlet_options_on_fresh_games import replay_menus
from shot_preparation import metres
from test_counterattack_outlet_context import cached_player
from unranked_defender_options import menu,SYSTEM

OUT=STUDY/'new-carrier-in-tackling-distance'


def arrival(rows,start):
    if start<1:
        return
    s=rows[start]['state']
    side,n=s['possession']
    if side!=1 or n<=0 or s['mode']!='normal' or s['score'][1]:
        return
    if rows[start-1]['state']['possession']==[1,n]:
        return
    for r in reversed(rows[max(0,start-15):start]):
        z=r['state']
        if z['mode']!='normal' or z['score']!=s['score']:
            return
        team,owner=z['possession']
        if team>=0:
            if (team,owner)!=(1,n):
                return team,owner
            return


def candidates(game):
    rows=game['decisions']
    for start in range(1,len(rows)-HORIZON-3):
        who=arrival(rows,start)
        if not who:
            continue
        initial=rows[start]['state']
        for t in range(start,start+4):
            row=rows[t]
            s=row['state']
            if (s['mode']!='normal' or s['possession']!=initial['possession'] or s['score']!=initial['score']
                    or row.get('unranked_defender_options')):
                break
            if not s['active']:
                continue
            bx,by=metres(s['ball'])
            if not (0<bx+54.4<=36 and abs(by)<=22 and dist(metres(s['ours'][s['active']]),(bx,by))<=4):
                continue
            offered=menu(game,t,row['reply'])
            if not offered:
                continue
            texts,tag=offered
            other='our' if who[0]==0 else 'their'
            intro=(f"The ball went from {other} #{who[1]} to their #{s['possession'][1]}. "
                   f"That opponent gained possession {(t-start)/10:.1f} s ago. ")
            yield t,'lost to opponent' if who[0]==0 else 'new opposing receiver',intro+texts[0],intro+texts[1],tag
            break


def cases(game):
    possible=list(candidates(game))
    Random(997264+game['seed']).shuffle(possible)
    chosen=[]
    for v in possible:
        if all(abs(v[0]-r[0])>=HORIZON for r in chosen):
            chosen.append(v)
        if len(chosen)==2:
            break
    return sorted(chosen)


def main():
    OUT.mkdir(exist_ok=True)
    plan=read(STUDY/'design.json')
    frozen_json(OUT/'design.json',dict(screen=plan['screen'],confirmation=plan['confirmation'],
        policy_sha256=file_hash(STUDY/'player/features.json'),method=(
        'Hypothesis from missed windows in the first full cohort, so treat its replay as development. '
        'Within 0.3 s of a new opposing carrier taking over from either team, identify the first available '
        'two-move choice if our active player is within 4 m of the ball and 36 m of our goal line. Stop if '
        'an ordinary two-order read occurred since the new touch. Ask in both orders including who lost or '
        'delivered the ball. Retain the usual button on disagreement. Sample up to two disjoint chances per '
        'fixture before observing outcomes, preserving all existing future reads and cooldowns. Compare both '
        'controls for eight seconds of native play; require >=4 changes with no further concessions or worse '
        'goal difference, plus fewer conceded goals or more stable regains without more box entries on '
        'the screen and the separate held cohort.')))
    report={}
    for phase in ('screen','confirmation'):
        if phase=='confirmation' and not read(STUDY/'screen.json')['passed']:
            break
        records=[]
        for i,seeds in enumerate(plan[phase],1):
            folder=STUDY/f'{phase}-{i}'/'challenger'
            while not (folder/'verified-decisions.json').exists():
                sleep(6)
            assert sorted(p['seed'] for p in read(folder/'verified-decisions.json') if p['verified_decisions']==3001)==seeds
            assert file_hash(folder/'features.json')==file_hash(STUDY/'player/features.json')
            cache=cached_player(folder)
            try:
                records.extend(collect([folder/f'match-{s}.json' for s in seeds],phase,cache,OUT,__file__))
            finally:
                cache.db.close()
                for c in cache.specialists.values():
                    c.db.close()
        totals={k:Counter() for k in ('usual','new_carrier')}
        changed=0
        for r in records:
            p=r['choices']
            b=p['basic'] if p['basic']==p['valued'] else p['usual']
            changed+=b!=p['usual']
            for name,button in [('usual',p['usual']),('new_carrier',b)]:
                totals[name].update(r['arms'][button]['outcomes'])
        a,b=totals.values()
        passed=bool(changed>=4 and b['goals_against']<=a['goals_against']
                    and b['goals_for']-b['goals_against']>=a['goals_for']-a['goals_against']
                    and (b['goals_against']<a['goals_against'] or
                         (b['stable_regain_by_8s']>a['stable_regain_by_8s'] and b['box_before_regain']<=a['box_before_regain'])))
        report[phase]=dict(positions=len(records),kind=Counter(r['kind'] for r in records),
                           changed=changed,totals=totals,passed=passed)
        save(OUT/'results.json',report)
        print(phase,len(records),changed,a['goals_against'],b['goals_against'],passed,flush=True)
        if not passed:
            break
    save(OUT/'decision.json',dict(advance=len(report)==2 and all(v['passed'] for v in report.values())))


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(SYSTEM,SYSTEM),outcomes)
    else:
        main()
