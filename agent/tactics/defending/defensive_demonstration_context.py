"""Restore the live defensive picture beside the two demonstrated native buttons."""
from math import dist
import re

from midfield_screen import BACK, MIDFIELD
from lead_reception import ahead, unit
from outlet_pass_intent import pair
from passing_targets import held_key
from player_context import ACTION_KEYS, KEY_TO_ACTION, messages_at
from short_pass_projection import projected
from shot_preparation import metres
from tactical_context import direction

SCOUT = re.compile(r'Phase their carrier\. From past demonstrations, the (clear|slight) preference is '
                   r'(\S)=[^.]+\. Alternative (\S)=[^.]+\.')


def eligible(s):
    side,carrier=s['possession']
    if s['mode']!='normal' or s['score'][1] or side!=1 or carrier<=0 or not s['active']:
        return False
    ball=metres(s['theirs'][carrier])
    return (0<ball[0]+54.4<=45 and abs(ball[1])<=26
            and dist(metres(s['ours'][s['active']]),ball)<=18)


def geometry(s):
    actor=s['active'];carrier=s['possession'][1]
    here=metres(s['ours'][actor]);ball=metres(s['theirs'][carrier])
    other=[(dist(metres(p),ball),j) for j,(p,on) in enumerate(zip(s['ours'],s['ours_active'])) if j and j!=actor and on]
    if not other:
        return
    gap,helper=min(other)
    return dict(actor=actor,carrier=carrier,dx=ball[0]-here[0],dy=ball[1]-here[1],depth=ball[0]+54.4,
        gap=dist(here,ball),helper=helper,helper_gap=gap,goal_side_cover=sum(
            metres(s['ours'][j])[0]<ball[0] and abs(metres(s['ours'][j])[1]-ball[1])<8 for _,j in other))


def offer(game,tick,original):
    s=game['decisions'][tick]['state']
    if not eligible(s):
        return
    source=messages_at(game,tick)
    text=source[1]['content']
    match=SCOUT.fullmatch(text)
    if not match:
        return
    strength,first,second=match.groups()
    if original not in (first,second):
        return
    f=geometry(s)
    if not f:
        return
    role=s['ours_roles'][f['actor']]
    name='midfielder' if role in MIDFIELD else 'back' if role in BACK else 'forward'
    h=held_key(s)
    heading=KEY_TO_ACTION.get(h,'none').replace('_',' ')
    x,y=f['dx'],f['dy']
    vx,vy=metres(s['theirs_direction'][f['carrier']])
    line=(f"Our goal is left. @ #{f['actor']} is a {name}, heading {heading}, "
          f"sprint {'on' if 'sprint' in s['sticky'] else 'off'}. Their #{f['carrier']} is "
          f"{abs(x):.1f} m {'left' if x<0 else 'right'} and {abs(y):.1f} m {'up' if y<0 else 'down'} from @, "
          f"{f['depth']:.0f} m from our goal line. At current speed the carrier moves "
          f"{abs(5*vx):.1f} m {'left' if vx<0 else 'right'} and {abs(5*vy):.1f} m {'up' if vy<0 else 'down'} in 0.5 s. "
          f"Our closest other outfielder #{f['helper']} is {f['helper_gap']:.1f} m from the ball. "
          f"{f['goal_side_cover']} other outfielders are goal-side within 8 m of the carrier's lateral position. ")
    return (source[0]['content'], text, line+text,
            dict(options=[first,second],original=original,strength=strength,**f))


def bearing(point, origin):
    if dist(point, origin) < .5:
        return 'here'
    return KEY_TO_ACTION[direction(point, origin)].replace('_', '-')


def messages(game, tick):
    row = game['decisions'][tick]
    tag = row['defensive_demonstration_context']
    s = row['state']
    f = geometry(s)
    me = metres(s['ours'][s['active']])
    ball = metres(s['theirs'][f['carrier']])
    touch = projected(s, 'theirs', f['carrier'], 3)
    block = ahead(touch, unit(-54.4 - touch[0], -touch[1]), 3)
    gap = f['gap']
    distance = 'under 3' if gap < 3 else '3-7' if gap < 7 else '7-12' if gap < 12 else '12-18'
    depth = 'under 18' if f['depth'] < 18 else '18-30' if f['depth'] < 30 else '30-45'
    side = 'goal-side' if f['dx'] > .75 else 'behind the carrier' if f['dx'] < -.75 else 'level'
    helper = 'A teammate is closer.' if f['helper_gap'] < gap else '@ is the closest outfielder.'
    first, second = tag['suggested']
    text = (f"Our goal left. Carrier {bearing(ball, me)} of @, {distance} m away, "
            f"{depth} m from our goal line. @ is {side}. {helper} "
            f"Other outfielders goal-side within 8 m of the carrier's lane: {f['goal_side_cover']}. "
            f"From @ to their projected next touch: {bearing(touch, me)}. "
            f"To block 3 m goal-side of that touch: {bearing(block, me)}. "
            f"Phase their carrier. From past demonstrations, the {tag['strength']} preference is "
            f"{first}={KEY_TO_ACTION[first].replace('_', ' ')}. Alternative {second}={KEY_TO_ACTION[second].replace('_', ' ')}.")
    return pair(game['system_prompt'], text)


def reconsider(game, tick, original, choose):
    row = game['decisions'][tick]
    if tick % game['features']['defensive_demonstration_context']['interval'] or not eligible(row['state']):
        return original
    source = messages_at(game, tick)
    match = SCOUT.fullmatch(source[1]['content'])
    if source[0]['content'] != game['system_prompt'] or not match or not geometry(row['state']):
        return original
    strength, first, second = match.groups()
    if original not in (first, second):
        return original
    row['defensive_demonstration_context'] = dict(
        original=original, suggested=[first, second], options=list(ACTION_KEYS), strength=strength)
    request = messages(game, tick)
    assert request[1]['content'].endswith(source[1]['content'])
    return choose(request)
