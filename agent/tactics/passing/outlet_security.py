"""Compare a pass and a carry using the same definitions of possession and progress."""
from math import dist, exp

from first_touch_danger import log_odds
from pass_delivery_value import BUTTONS, NAMES
from pass_release_routes import route
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from short_pass_projection import UNIT, projected
from shot_preparation import metres

SUPPORTED = set(BUTTONS) | set(UNIT) | {'5', 'r', 'R'}
TARGETS = ('settled_home_loss', 'controlled_progress', 'receiver_control')


def features(s, button):
    heading = held_key(s)
    if button not in SUPPORTED or heading not in UNIT:
        return
    n = s['active']
    origin = metres(s['ball'])
    aim = button if button in UNIT else heading
    ux, uy = UNIT[aim]
    is_kick = button in BUTTONS
    receiver = None
    lane = None
    if is_kick:
        path = route(s, heading, button)
        if not path:
            return
        receiver = path['shirt']
        target = projected(s, 'ours', receiver, 4)
        lane = path['lane']
    else:
        target = (origin[0]+5*ux, origin[1]+5*uy)
    rivals = [projected(s, 'theirs', j, 3) for j,on in enumerate(s['theirs_active']) if on]
    support = [projected(s, 'ours', j, 3) for j,on in enumerate(s['ours_active'])
               if on and j not in (0,n,receiver)]
    if not rivals:
        return
    midpoint = tuple((a+b)/2 for a,b in zip(origin,target))
    vx,vy = metres(s['ours_direction'][n])
    sprinting = button == 'r' or (button != 'R' and 'sprint' in s['sticky'])
    base = [float(button==k) for k in BUTTONS] + [float(sprinting), float(button in UNIT), float(button=='5')]
    geometry = [origin[0], abs(origin[1]), ux, uy*(1 if origin[1]>=0 else -1),
                vx*ux+vy*uy, min(dist(origin,r) for r in rivals), target[0]-origin[0],
                abs(target[1]), min(dist(target,r) for r in rivals),
                min(dist(midpoint,r) for r in rivals) if lane is None else lane,
                min((dist(target,p) for p in support),default=60),
                sum(p[0]<target[0] and abs(p[1]-target[1])<13 for p in support),
                int(receiver==0), int(is_kick and path['offside'])]
    return base, geometry


def outcomes(states, initial):
    """A one-frame opposition touch can be recovered before it becomes a settled loss."""
    first = None
    home_loss = settled = progress = received = danger = False
    own_ticks = rival_ticks = shirt_ticks = 0
    last_shirt = None
    regained = False
    for age,s in enumerate(states[:70], 1):
        if s['score'] != initial['score'] or s['mode'] != 'normal':
            if first and home_loss and not regained and age-first<=20 and s['score'][1]>initial['score'][1]:
                settled = danger = True
            break
        side,shirt = s['possession']
        if first is None and age<=50 and side==1:
            first,home_loss = age,s['ball'][0]<0
        own_ticks = own_ticks+1 if side==0 else 0
        rival_ticks = rival_ticks+1 if side==1 else 0
        shirt_ticks = shirt_ticks+1 if side==0 and shirt==last_shirt else int(side==0)
        last_shirt = shirt if side==0 else None
        if age<=50:
            if own_ticks>=5 and (s['ball'][0]-initial['ball'][0])*54.4>=8:
                progress = True
            if shirt_ticks>=5 and shirt!=initial['active']:
                received = True
        if first is not None:
            regained |= own_ticks>=5
            if home_loss and not regained and age-first<=20:
                box = side==1 and s['ball'][0]<-.7 and abs(s['ball'][1])<.24
                settled |= (rival_ticks>=5 and s['ball'][0]<0) or box
                danger |= box
    return dict(settled_home_loss=settled,controlled_progress=progress,receiver_control=received,
                first_touch_home_loss=home_loss,box_or_goal=danger)


def forecasts(s,button,model):
    parts = features(s,button)
    if parts is None:
        return
    vector = parts[0]+parts[1] if model['geometry'] else parts[0]
    return {k:1/(1+exp(-max(-30,min(30,log_odds(vector,v))))) for k,v in model['heads'].items()}


def description(s,button,model):
    pred=forecasts(s,button,model)
    if not pred:
        return
    name=NAMES.get(button,KEY_TO_ACTION[button].replace('_',' '))
    return (f"{button}={name}, settled loss in our half {pred['settled_home_loss']:.0%}, "
            f"advance 8 m under control {pred['controlled_progress']:.0%}, "
            f"teammate controls it {pred['receiver_control']:.0%}")


def compare_options(text,s,tag,model):
    if tag.get('pass_situation')!='fresh':
        return
    order=tag['options']
    start=text.index(order[0]+'=')
    options=text[start:].split(' | ')
    updated=[]
    for k,option in zip(order,options,strict=True):
        detail=description(s,k,model)
        if detail is None:
            return
        body,source=option.rsplit(' (',1)
        if '. If a teammate receives, ' in body:
            detail+='. If a teammate receives, '+body.split('. If a teammate receives, ',1)[1]
        updated.append(detail+' ('+source)
    return (text[:start]+'Five-second outlook for either choice. A settled loss means they keep it, '
            'reach our box or score after a turnover. '+' | '.join(updated))
