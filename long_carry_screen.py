"""Let the controlled player choose who engages a sustained carry through midfield."""
from math import dist

from delivery_approach import displacement
from hard_defense_rl import LABELS
from lead_reception import ahead, unit
from midfield_screen import BACK, MIDFIELD, shape
from opponent_receiver import probabilities, weights
from passing_targets import held_key
from short_pass_projection import UNIT, projected
from shot_preparation import metres
from switch_forecast import encode


def cue(rows, t):
    if t < 15 or t % 3:
        return
    s = rows[t]['state']
    side, carrier = s['possession']
    if side != 1 or carrier <= 0 or not s['active'] or s['score'][1] or s['mode'] != 'normal':
        return
    x,y = metres(s['theirs'][carrier])
    if not 30 < x + 54.4 <= 55 or abs(y) > 24:
        return
    segment = rows[t-15:t+1]
    if segment[0]['state']['possession'] != [1,carrier]:
        return
    loose = 0
    for r in segment:
        z = r['state']
        if z['score'] != s['score'] or z['mode'] != 'normal' or z['possession'] not in ([1,carrier],[-1,-1]):
            return
        loose = loose + 1 if z['possession'][0] == -1 else 0
        if loose > 3:
            return
    gained = metres(segment[0]['state']['theirs'][carrier])[0] - x
    if gained < 2.5:
        return
    f = shape(s)
    if not f:
        return
    role = 'midfielder' if f['role'] in MIDFIELD else 'back' if f['role'] in BACK else 'forward'
    return dict(carrier=carrier, actor=s['active'], role=role, screened=f['screened'],
        mids_goal_side=f['goal_side_mids'], depth_m=round(x+54.4,1), gap_m=round(f['distance'],1),
        helper_m=round(f['help_distance'],1), trailing=metres(s['ours'][s['active']])[0]>x+.5,
        advanced_m=round(gained,1))


def openings(rows):
    armed = True
    own = 0
    for t,r in enumerate(rows):
        s = r['state']
        if s['score'][1]:
            return
        if s['mode'] != 'normal' or (t and s['score'] != rows[t-1]['state']['score']):
            armed = True
            own = 0
            continue
        own = own+1 if s['possession'][0]==0 else 0
        if own>=5:
            armed = True
        if s['possession'][0]==1:
            x,y=metres(s['ball'])
            if x+54.4<=28 and abs(y)<=20:
                armed = False
        if armed and (info:=cue(rows,t)):
            armed = False
            yield t,info


def opening_at(rows, tick):
    """Return the first sustained carry in the current attack using only observations up to tick."""
    info = cue(rows, tick)
    if not info:
        return
    consecutive_own = 0
    for i in range(tick, -1, -1):
        s = rows[i]['state']
        if s['mode'] != 'normal' or (i and s['score'] != rows[i-1]['state']['score']):
            return info if i < tick else None
        consecutive_own = consecutive_own + 1 if s['possession'][0] == 0 else 0
        if consecutive_own >= 5:
            return info
        if s['possession'][0] == 1:
            x, y = metres(s['ball'])
            if x + 54.4 <= 28 and abs(y) <= 20:
                return
        if i < tick and cue(rows, i):
            return
    return info


def menu(game,t,info,original):
    if original not in LABELS or info['screened'] or info['role']=='forward':
        return
    rows = game['decisions']
    s = rows[t]['state']
    actor,carrier = info['actor'],info['carrier']
    touch = projected(s,'theirs',carrier,6)
    axis = unit(-54.4-touch[0], -touch[1])
    # Stand between the carrier and goal, in front of the supporting backs.
    f = shape(s)
    goal_side_distance = min(10.,max(4.,touch[0]-(54.4*f['line']+6.)))
    screen = ahead(touch,axis,goal_side_distance)
    me = metres(s['ours'][actor])
    motion = game['features']['defend_wide_delivery']['approach_model']
    headings = list(UNIT)
    if held_key(s) in UNIT:
        headings.append('R' if 'sprint' in s['sticky'] else 'r')
    endpoint = {k:ahead(me,displacement(s,k,6,motion),1) for k in headings}
    def closest(point):
        return min(headings,key=lambda k:dist(endpoint[k],point))
    approach,cover = closest(touch),closest(screen)
    buttons = {original,approach,cover}
    mates = {j:projected(s,'ours',j,6) for j,on in enumerate(s['ours_active']) if on and j not in (0,actor)}
    mids = [j for j in mates if s['ours_roles'][j] in MIDFIELD]
    if not mids:
        return
    helper = min(mates,key=lambda j:dist(mates[j],touch))
    mid = min(mids,key=lambda j:dist(mates[j],screen))
    case = game['features']['reachable_handoff']
    x,mask = encode(s,rows[max(0,t-12):t])
    p = probabilities(x,mask,weights(case['path'],case['sha256']))
    next_shirt=int(p.argmax())
    switch=None
    if (info['role']=='back' and next_shirt in mids and p[next_shirt]>=.65 and
            dist(mates[next_shirt],screen)+1<dist(me,screen)):
        buttons.add('w')
        switch=f'Likely switch to midfielder #{next_shirt} ({p[next_shirt]:.0%}). '
    if len(buttons)<2:
        return
    keys=sorted(buttons)
    plain=(f'Their #{carrier} is carrying through midfield toward our left goal. @ #{actor} is a '
           f'{info["role"]}. '+' | '.join(f"{k}={LABELS[k].replace('_',' ')}" for k in keys))
    detail=(f'Their #{carrier} gained {info["advanced_m"]:.1f} m in 1.5 s. Our goal is left, '
            f'{info["depth_m"]:.0f} m behind the ball. No midfielder screens the direct route. '
            f'@ #{actor} ({info["role"]}) is {info["gap_m"]:.1f} m from the carrier. '
            f'If their runs continue for 0.6 s, teammate #{helper} will be {dist(mates[helper],touch):.1f} m '
            f'from the carrier and midfielder #{mid} will be {dist(mates[mid],screen):.1f} m from the '
            f'screening point, {goal_side_distance:.0f} m goal-side of the carrier. '+(switch or '')+
            'Each held direction gives estimated metres to the carrier / screening point. ')
    labels=[]
    for k in keys:
        text=LABELS[k].replace('_',' ')
        end=endpoint.get(k)
        if end is None and (d:=displacement(s,k,6,motion)) is not None:
            end=ahead(me,d,1)
        if end is not None:
            text+=f', {dist(end,touch):.1f} / {dist(end,screen):.1f}'
        labels.append(k+'='+text)
    return plain,detail+' | '.join(labels),dict(**info,options=keys,press=approach,cover=cover,
        original=original,helper=helper,mid=mid,switch_target=next_shirt if switch else None)


def prompt(game, tick, original):
    from outlet_pass_intent import pair
    info = opening_at(game['decisions'], tick)
    if not info or not (offer := menu(game, tick, info, original)):
        return
    plain, detail, tag = offer
    cfg = game['features']['long_carry_screen']
    return pair(cfg['system'], {'basic': plain, 'valued': detail}[cfg['wording']]), tag


def reconsider(game, tick, original, choose):
    if offer := prompt(game, tick, original):
        messages, tag = offer
        game['decisions'][tick]['long_carry_screen'] = tag
        return choose(messages)
    return original


def messages(game, tick):
    tag = game['decisions'][tick]['long_carry_screen']
    message, rebuilt = prompt(game, tick, tag['original'])
    assert rebuilt == tag
    return message
