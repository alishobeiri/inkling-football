"""Show the available crossing routes to a central onside teammate at the current aim."""
from math import dist

from moving_offside import projection
from offside_attempt import initial_request
from onside_passing import margin, POWER
from outlet_pass_intent import pair
from pass_release_routes import for_receiver
from passing_targets import held_key
from phase_controls import prompt_keys
from player_context import KEY_TO_ACTION
from sampling_protocol import displayed_keys, MENU_SUFFIX
from short_pass_projection import projected, ranked_receivers
from shot_preparation import metres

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


def briefing(game,t,original):
    rows = game['decisions']
    s = rows[t]['state']
    if original not in KEY_TO_ACTION:
        return
    routes = targets(s)
    if not routes or not initial_request(rows,t):
        return
    options = sorted({original,*routes})
    if len(options)<2:
        return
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
    tag = dict(original=original,options=options,receivers={k:v['shirt'] for k,v in routes.items()})
    return *menus,tag


def reconsider(game,tick,original,choose):
    cfg=game['features']['central_runner_cross']
    if tick % cfg['interval']:
        return original
    rows=game['decisions']
    if any(r.get('central_runner_cross') for r in rows[max(0,tick-cfg['cooldown']+1):tick]):
        return original
    offer=briefing(game,tick,original)
    if offer:
        _,text,tag=offer
        rows[tick]['central_runner_cross']=tag
        return choose(pair(cfg['system'],text))
    return original


def messages(game,tick):
    tag=game['decisions'][tick]['central_runner_cross']
    _,text,rebuilt=briefing(game,tick,tag['original'])
    assert rebuilt==tag
    return pair(game['features']['central_runner_cross']['system'],text)
