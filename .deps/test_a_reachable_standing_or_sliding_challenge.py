"""Offer the native slide on ordinary close duels, measuring its cost as well as its defensive benefit."""
from collections import Counter
from math import dist
from pathlib import Path
from random import Random
from time import sleep
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from match_store import save
from phase_controls import prompt_keys
from play_crowded_warning import read
from player_context import KEY_TO_ACTION
from qualify_unranked_defender_options import OUT as STUDY
from replay_hard_game_choices import HORIZON
from replay_outlet_options_on_fresh_games import replay_menus
from replay_slide_at_a_close_concession import OUT as DIAGNOSTIC,measure
from sampling_protocol import MENU_SUFFIX,displayed_keys
from short_pass_projection import projected
from shot_preparation import metres
from test_counterattack_outlet_context import cached_player

OUT=STUDY/'reachable-standing-or-sliding-challenge'
SYSTEM=('You defend the left goal as @. A slide can win a reachable ball from the front or side. '
        'Missing leaves you on the ground and risks a foul. Judge the ball, the rival and the cover behind you. '
        'Choose the displayed move that protects our goal.'+MENU_SUFFIX)


def offer(game,t):
    row=game['decisions'][t]
    s=row['state'];n=s['active'];side,rival=s['possession']
    key=row['reply']
    if (side!=1 or rival<=0 or not n or s['score'][1] or s['mode']!='normal' or s['ball'][2]>.65 or
            key not in '123456789rRx'):
        return
    ball=metres(s['ball'])
    me=metres(s['ours'][n])
    carrier=metres(s['theirs'][rival])
    depth=54.4+ball[0]
    gap=dist(me,ball)
    if not (2<=depth<=36 and abs(ball[1])<=22 and gap<=3.2):
        return
    axis=((-54.4-carrier[0]),-carrier[1])
    length=dist(axis,(0,0))
    if length<.1:
        return
    front=sum((a-b)*u/length for a,b,u in zip(me,carrier,axis))
    if front<-.25:
        return
    after=dist(projected(s,'ours',n,2),projected(s,'theirs',rival,2))
    if gap>2.4 and after>2.4:
        return
    mates=[(dist(metres(v),ball),j) for j,(v,on) in enumerate(zip(s['ours'],s['ours_active'])) if j not in (0,n) and on]
    if not mates:
        return
    help_gap,helper=min(mates)
    if help_gap+1<gap:
        return
    cover=sum(metres(s['ours'][j])[0]<ball[0] and abs(metres(s['ours'][j])[1]-ball[1])<8 for _,j in mates)
    location='inside our penalty area' if depth<=16.5 and abs(ball[1])<=20.16 else 'outside our penalty area'
    intro=(f'@ #{n} is {gap:.1f} m from the ball, {location}. The ball is with their #{rival}. '
           f'@ is {front:.1f} m goal-side along the shooting line. At current speeds @ and the carrier '
           f'will be {after:.1f} m apart in 0.2 s. Our closest other outfielder #{helper} is '
           f'{help_gap:.1f} m from the ball. {cover} others are goal-side within 8 m of this lane. ')
    action='continue current movement' if key=='5' else KEY_TO_ACTION[key].replace('_',' ')
    parts=[f'{key}={action}, stay on your feet','t=slide to challenge for the ball now']
    texts=[intro+' | '.join(parts),intro+' | '.join(reversed(parts))]
    assert all(set(displayed_keys(x,prompt_keys(SYSTEM)))=={key,'t'} for x in texts)
    return t,location,*texts,dict(options=[key,'t'])


def cases(game):
    ticks=list(range(0,len(game['decisions'])-HORIZON,4))
    Random(272371+game['seed']).shuffle(ticks)
    selected=[]
    for t in ticks:
        if all(abs(t-r[0])>=HORIZON for r in selected) and (item:=offer(game,t)):
            selected.append(item)
        if len(selected)==2:
            break
    return sorted(selected)


def main():
    OUT.mkdir(exist_ok=True)
    plan=read(STUDY/'design.json')
    frozen_json(OUT/'design.json',dict(screen=plan['screen'],confirmation=plan['confirmation'],
        method=('On verified whole-game trajectories including attacks that never scored, search every fourth tick '
        'for a ground ball within 3.2 m of @, no much nearer teammate, and a front/side reach within 2.4 m '
        'now or in 0.2 s. Within 36 m of goal, offer the normal standing movement or the legal slide in both '
        'orders. Use a slide only on unanimous hosted choice. Select up to two opportunities per fixture without '
        'outcome information. Compare native 8-second trajectories of both buttons and all hosted decisions. '
        'Require >=5 voluntary slides, no more goals against, own-half free kicks, penalties or dismissals, '
        'no worse goal difference, and either fewer conceded goals or more stable regains without additional '
        'box entries on each independent set. Trigger this study only if the prior diagnostic finds that at '
        'least one otherwise unavoidable concession was absent for eight seconds following a single slide.')))
    while not (DIAGNOSTIC/'results.json').exists():
        sleep(4)
    diagnostic=read(DIAGNOSTIC/'results.json')['screen']
    if diagnostic['totals']['slide']['goals_against']>=diagnostic['totals']['usual']['goals_against']:
        save(OUT/'decision.json',dict(advance=False,reason='No net decrease in the diagnostic concessions.'))
        return
    report={}
    for phase in ('screen','confirmation'):
        if phase=='confirmation' and not read(STUDY/'screen.json')['passed']:
            break
        records=[]
        for i,seeds in enumerate(plan[phase],1):
            d=STUDY/f'{phase}-{i}'/'challenger'
            while not (d/'verified-decisions.json').exists():
                sleep(6)
            assert sorted(r['seed'] for r in read(d/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
            cache=cached_player(d)
            try:
                records.extend(collect([d/f'match-{s}.json' for s in seeds],phase,cache,OUT,__file__))
            finally:
                cache.db.close()
                for c in cache.specialists.values():
                    c.db.close()
        totals={k:Counter() for k in ('usual','hosted','always_slide')}
        chosen=0
        for row in records:
            p=row['choices']
            pick=p['basic'] if p['basic']==p['valued'] else p['usual']
            chosen+=pick=='t'
            for arm,key in [('usual',p['usual']),('hosted',pick),('always_slide','t')]:
                totals[arm].update(row['arms'][key]['outcomes'])
        a,b=totals['usual'],totals['hosted']
        passed=bool(chosen>=5 and all(b[k]<=a[k] for k in ('goals_against','own_half_free_kicks','own_half_penalties','our_dismissals'))
                    and b['goals_for']-b['goals_against']>=a['goals_for']-a['goals_against']
                    and (b['goals_against']<a['goals_against'] or
                         (b['stable_regain_by_8s']>a['stable_regain_by_8s'] and b['box_before_regain']<=a['box_before_regain'])))
        report[phase]=dict(positions=len(records),chosen=chosen,totals=totals,passed=passed)
        save(OUT/'results.json',report)
        print(phase,len(records),chosen,a['goals_against'],b['goals_against'],passed,flush=True)
        if not passed:
            break
    save(OUT/'decision.json',dict(advance=len(report)==2 and all(v['passed'] for v in report.values())))


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(SYSTEM,SYSTEM),measure,extra_buttons=lambda _:dict(slide='t'))
    else:
        main()
