"""Test whether naming a reachable inside receiver helps Inkling create a goal from the wing."""
from collections import Counter
from math import dist
from pathlib import Path
from random import Random
import sys

from compare_clean_defenses import frozen_json
from match_store import save
from measure_first_defender_action_values import MATCHES, OUT as VALUES
from moving_offside import projection
from offside_attempt import initial_request
from onside_passing import margin, POWER
from pass_release_routes import for_receiver
from passing_targets import held_key
from phase_controls import prompt_keys
from play_crowded_warning import read
from player_context import KEY_TO_ACTION
from qualify_inkling import file_hash
from replay_early_midfield_cover import matched_records
from replay_hard_game_choices import HORIZON, measures
from replay_outlet_options_on_fresh_games import replay_menus
from sampling_protocol import displayed_keys, MENU_SUFFIX
from short_pass_projection import projected, ranked_receivers
from shot_preparation import metres

OUT = MATCHES/'an-onside-central-runner-from-the-wing'
SYSTEM = ('Attack the right goal. A pass from the wing can give a central teammate a shot. '
          'Look for room to receive and avoid losing the ball. Choose one displayed button.'+MENU_SUFFIX)


def targets(s):
    n = s['active']
    if not n or s['mode']!='normal' or s['score'][1] or s['possession']!=[0,n]:
        return {}
    origin = metres(s['ball'])
    x,y = origin
    heading = held_key(s)
    if x<26 or abs(y)<12 or heading not in (('7','8','9') if y>0 else ('1','2','3')):
        return {}
    offers = {}
    for k in ('p','h'):
        rankings = [ranked_receivers(s,heading,t,54.4*POWER[k]) for t in (0,4)]
        shirt = rankings[0][0][1]
        if not shirt or rankings[1][0][1]!=shirt:
            continue
        clearance = -max(margin(s,shirt),projection(s,shirt,4))
        dest = projected(s,'ours',shirt,4)
        length = dist(origin,dest)
        if clearance<.4 or dest[0]<26 or abs(dest[1])>abs(y)-4 or not 5<=length<=34:
            continue
        f = for_receiver(s,shirt,k)
        if f['room']<1.5 or (k=='p' and f['lane']<1.25) or (k=='h' and length<12):
            continue
        offers[k] = dict(shirt=shirt,role=f['role'],depth=54.4-dest[0],width=abs(dest[1]),
                         space=f['room'],lane=f['lane'],onside=clearance,length=length)
    return offers


def cases(game):
    rows = game['decisions']
    ticks = list(range(0,len(rows)-HORIZON,4))
    Random(538490+game['seed']).shuffle(ticks)
    found = []
    for t in ticks:
        s = rows[t]['state']
        original = rows[t]['reply']
        if original not in KEY_TO_ACTION or any(abs(t-b[0])<HORIZON for b in found):
            continue
        routes = targets(s)
        if not routes or not initial_request(rows,t):
            continue
        options = sorted({original,*routes})
        if len(options)<2:
            continue
        if (t+s['active'])%3:
            options.reverse()
        x,y = metres(s['ball'])
        intro = (f"@ #{s['active']} has the ball on the wing, {54.4-x:.0f} m from their goal line "
                 f"and {abs(y):.0f} m wide. Already facing infield. ")
        plain = []
        detailed = []
        for k in options:
            action = 'lofted cross' if k=='h' else 'short ground pass' if k=='p' else KEY_TO_ACTION[k].replace('_',' ')
            desc = f'{k}={action}'
            plain.append(desc)
            if k in routes:
                f = routes[k]
                desc += (f" toward likely #{f['shirt']} {f['role']}, {f['depth']:.0f} m from their line, "
                         f"{f['width']:.0f} m wide, {f['onside']:.1f} m onside, "
                         f"nearest defender about {f['space']:.0f} m from reception")
                if k=='p':
                    desc += f", ground lane clearance {f['lane']:.1f} m"
            detailed.append(desc)
        menus = [intro+' | '.join(lines) for lines in (plain,detailed)]
        assert all(list(displayed_keys(text,prompt_keys(SYSTEM)))==options for text in menus)
        found.append((t,'on the wing and facing inside',*menus,dict(original=original,options=options)))
        if len(found)==2:
            break
    return sorted(found)


def outcome(states,initial):
    z = measures(states,initial)
    routes = targets(initial)
    n = initial['active']
    first = None
    streak = 0
    central = False
    last = None
    for s in states:
        if s['score']!=initial['score'] or s['mode']!='normal' or s['possession'][0]==1:
            break
        team,owner = s['possession']
        if team!=0 or owner==n:
            last=None
            streak=0
            continue
        if first is None:
            first=owner
        streak = streak+1 if owner==last else 1
        last = owner
        x,y = metres(s['ball'])
        central |= streak>=3 and x>=26 and abs(y)<=14
    z.update(central_control=int(central),teammate_receipt=int(first is not None))
    for k in ('p','h'):
        z['named_'+k] = int(k in routes and first==routes[k]['shirt'])
    return z


def main():
    OUT.mkdir(exist_ok=True)
    design = read(VALUES/'design.json')
    groups = {k:design[k] for k in ('screen','confirmation','fresh')}
    frozen_json(OUT/'design.json',dict(groups=groups,features=file_hash(MATCHES/'player/features.json'),
        method='Test open-play wide carries while our clean sheet is intact. Require an inward held direction, no recent kick request, and the same central onside receiver estimate now and four ticks ahead. Offer the ordinary button and viable short or lofted deliveries. Compare simple labels with receiver, position, onside buffer and defender distances. Select up to two nonoverlapping states per match before reading outcomes. Inkling controls each following tick. Compare goals for and against through eight seconds and central teammate control for three consecutive ticks before losing the ball. A menu advances when at least five buttons change, goals for do not decrease, goals against do not increase, and goals scored or central receptions strictly improve. Require the chosen menu to pass three separate groups before full games.'))
    results = {}
    chosen = None
    for group,blocks in groups.items():
        rows = matched_records(group,blocks,OUT,__file__)
        totals = {k:Counter() for k in ('usual','basic','valued')}
        for row in rows:
            for arm,counts in totals.items():
                key = row['choices'][arm]
                z = row['arms'][key]['outcomes']
                counts.update(z)
                counts.update(changes=int(key!=row['choices']['usual']),short=int(key=='p'),loft=int(key=='h'))
        a = totals['usual']
        def passes(b):
            return (b['changes']>=5 and b['goals_for']>=a['goals_for'] and b['goals_against']<=a['goals_against']
                    and (b['goals_for']>a['goals_for'] or b['central_control']>a['central_control']))
        if group=='screen':
            available = [k for k in ('valued','basic') if passes(totals[k])]
            chosen = max(available,key=lambda k:(totals[k]['goals_for']-totals[k]['goals_against'],
                          totals[k]['central_control'])) if available else None
            frozen_json(OUT/'selection.json',dict(menu=chosen))
        passed = bool(chosen and passes(totals[chosen]))
        results[group] = dict(positions=len(rows),totals=totals,chosen=chosen,passed=passed)
        save(OUT/'results.json',results)
        print(group,len(rows),[(k,c['goals_for'],c['central_control']) for k,c in totals.items()],passed,flush=True)
        if not passed:
            break
    save(OUT/'decision.json',dict(menu=chosen,advance=len(results)==3 and all(v['passed'] for v in results.values())))


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(SYSTEM,SYSTEM),outcome)
    else:
        main()
