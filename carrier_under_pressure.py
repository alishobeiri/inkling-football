"""Read an approaching challenge after the carrier has the ball under control."""
from math import dist

import numpy as np

from passing_targets import held_key
from player_context import ACTION_KEYS, KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT, projected
from shot_preparation import metres

def cue(rows, tick):
    s = rows[tick]['state']
    n = s['active']
    if (tick < 3 or not n or s['mode'] != 'normal' or s['score'][1] or s['ball'][0] >= 0
            or s['possession'] != [0,n]):
        return
    recent = [r['state'] for r in rows[tick-3:tick]]
    if any(z['mode'] != 'normal' or z['possession'] != [0,n] or z['active'] != n for z in recent):
        return
    me = metres(s['ours'][n])
    opponents = [j for j,on in enumerate(s['theirs_active']) if on]
    distance, rival = min((dist(me,metres(s['theirs'][j])), j) for j in opponents)
    if distance > 5:
        return
    closing = dist(projected(s, 'ours', n, 4), projected(s, 'theirs', rival, 4))
    if min(distance,closing) > 2.75:
        return
    ball = metres(s['ball'])
    return dict(actor=n, distance=round(distance,2), next_gap=round(closing,2),
                distance_to_ball=round(dist(me,ball),2), rival=rival, aim=held_key(s),
                sprint='sprint' in s['sticky'], close_control='dribble' in s['sticky'])


METRICS = ('lost', 'retained', 'teammate', 'advanced', 'gf', 'ga')
UTILITY = np.array([-1., .7, .25, .35, 2., -3.])
SYSTEM = ('You control @ and attack the right goal. A defender is approaching your next touch in our half. '
          'Compare your usual button with an alternative tested in similar positions. Choose one button '
          'to protect our goal and keep the attack moving. Movement and sprint stay held.' + MENU_SUFFIX)


def vector(rows, t, key, info):
    s = rows[t]['state']
    n, rival = info['actor'], info['rival']
    me = np.array(metres(s['ours'][n]))
    rival_offset = np.array(metres(s['theirs'][rival])) - me
    rival_axis = rival_offset / max(.1,np.linalg.norm(rival_offset))
    motion = np.array(metres(s['ours_direction'][n]))
    relative_velocity = np.array(metres(s['theirs_direction'][rival])) - motion
    held = np.asarray(UNIT.get(held_key(s), (0,0)))
    direction = np.asarray(UNIT.get(key, held))
    next_ball = np.array(metres(s['ball'])) + 3*np.array(metres(s['ball_direction']))
    lane = float(np.linalg.norm(rival_offset+4*relative_velocity-1.2*(direction-held)))
    turn = direction @ held
    action = [1., float(key in UNIT), *(float(key==button) for button in ('p','h','l','r','R','d','5')),
              direction[0], direction @ rival_axis, direction @ motion, turn, lane/5,
              dist(next_ball, me+3*motion+direction-held)/4]
    pending = any(z['reply'] in ('p','h','l','s') for z in rows[max(t-5,0):t])
    context = [1., min(5,info['distance'])/5, min(5,info['next_gap'])/5,
               min(3,info['distance_to_ball'])/3, me[0]/54.4, abs(me[1])/34,
               np.linalg.norm(motion), relative_velocity @ rival_axis, float(info['sprint']), float(pending)]
    return np.outer(context,action).ravel()


def briefing(rows, tick, original, cfg):
    if original not in ACTION_KEYS or any(r.get('carrier_under_pressure') for r in rows[max(0,tick-30):tick]):
        return
    info = cue(rows,tick)
    if not info:
        return
    keys = [original,*UNIT,'p','l','h']
    if info['sprint']:
        keys.append('R')
    if not info['close_control']:
        keys.append('d')
    keys = list(dict.fromkeys(keys))
    x = np.stack([vector(rows,tick,k,info) for k in keys])
    routes = None
    if cfg.get('outlet_routes'):
        from carrying_outlet_routes import allowable_alternative, routes_for_actions
        routes = routes_for_actions(rows,tick,keys)
        x = np.column_stack((x,np.stack([routes[k][0] for k in keys])))
        keep = [i for i,k in enumerate(keys) if i==0 or allowable_alternative(k,routes[k][1])]
        keys = [keys[i] for i in keep]
        x = x[keep]
    deltas = (x-x[0]) @ np.asarray(cfg['weights'])
    values = deltas @ UTILITY
    j = int(values.argmax())
    if j==0 or values[j]<=cfg['cut']:
        return
    alternative=keys[j]
    s=rows[tick]['state']
    me=metres(s['ours'][info['actor']])
    rival=metres(s['theirs'][info['rival']])
    side='ahead of you' if rival[0]>me[0]+1 else 'behind you' if rival[0]<me[0]-1 else 'beside you'
    intro=(f"@ #{info['actor']} has the ball {54.4+me[0]:.0f} m from our goal. Their #{info['rival']} "
           f"is {info['distance']:.1f} m {side}, projected gap {info['next_gap']:.1f} m in 0.4 s. "
           f"Aim {KEY_TO_ACTION.get(info['aim'],'none').replace('_',' ')}, sprint {'on' if info['sprint'] else 'off'}. ")
    order=[original,alternative] if (s['active']+tick)%2 else [alternative,original]
    names={k:KEY_TO_ACTION[k].replace('_',' ') for k in order}
    if routes and cfg.get('describe_routes',True):
        from carrying_outlet_routes import description
        for k in order:
            names[k]+=description(k,routes[k][1])
    names[original]+=' (usual)'
    names[alternative]+=' (alternative)'
    d=deltas[j]
    estimates=[round(float(np.clip(v,-1,1))*100) for v in d[:4]]
    detail=(f"Compared with the usual button, the alternative changes the estimated three-second chance "
            f"of losing the ball by {estimates[0]:+d} percentage points, a teammate getting it by "
            f"{estimates[2]:+d}, and advancing 8 m by {estimates[3]:+d}. ")
    choices=' | '.join(k+'='+names[k] for k in order)
    return intro+detail+choices, dict(original=original,alternative=alternative,options=order,
            actor=info['actor'],rival=info['rival'],estimated_change=estimates)


def reconsider(game,tick,original,choose):
    from outlet_pass_intent import pair
    cfg=game['features']['carrier_under_pressure']
    if menu:=briefing(game['decisions'],tick,original,cfg):
        text,tag=menu
        game['decisions'][tick]['carrier_under_pressure']=tag
        return choose(pair(cfg['system'],text))
    return original


def messages(game,tick):
    from outlet_pass_intent import pair
    cfg=game['features']['carrier_under_pressure']
    saved=game['decisions'][tick]['carrier_under_pressure']
    text,tag=briefing(game['decisions'],tick,saved['original'],cfg)
    assert tag==saved
    return pair(cfg['system'],text)


