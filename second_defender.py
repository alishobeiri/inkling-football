"""Describe the cover defender's options as a teammate challenges for the ball."""
from math import dist, hypot

from passing_targets import held_key
from player_context import KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT, projected
from shot_preparation import metres
from tactical_context import direction

SYSTEM = ('You control @, the covering outfielder. Our goal is left. A teammate is already challenging. '
          'Decide whether to collect the second ball or protect the direct route to goal. '
          'Keep the line when our challenger can win it alone. Choose one displayed button.' + MENU_SUFFIX)
GOAL = (-54.4, 0.)


def contest(s):
    actor = s['active']
    side, owner = s['possession']
    if (actor <= 0 or side == 0 or s['mode'] != 'normal' or not -.97 < s['ball'][0] < 0
            or s['ball'][2] > 1.3):
        return
    ball = metres(s['ball'])
    others = [(dist(metres(p),ball),n) for n,(p,on) in enumerate(zip(s['ours'],s['ours_active'])) if on and n not in (0,actor)]
    if not others:
        return
    gap, challenger = min(others)
    pos = metres(s['ours'][actor]); distance = dist(pos,ball)
    if gap > 3.65 or not gap + .7 <= distance <= 16 or pos[0] > ball[0]+2:
        return
    rival = owner if side==1 else min((dist(metres(p),ball),j) for j,(p,on) in enumerate(zip(s['theirs'],s['theirs_active'])) if on)[1]
    enemy = metres(s['theirs'][rival]); enemy_gap = dist(enemy,ball)
    if rival == 0 or enemy_gap > 4:
        return
    if side == 1:
        landing = projected(s,'theirs',rival,4)
    else:
        vx,vy=metres(s['ball_direction']); speed=hypot(vx,vy)
        horizon=min(4,5/max(.01,speed)); landing=(ball[0]+vx*horizon,ball[1]+vy*horizon)
    depth = dist(landing,GOAL)
    if depth < 1:
        return
    cover_distance = min(8.,.60*depth)
    cover = tuple(a+(b-a)*cover_distance/depth for a,b in zip(landing,GOAL))
    step_key=direction(landing,pos)
    cover_key=direction(cover,pos) if dist(cover,pos)>1.25 else ('x' if held_key(s) else '5')
    if step_key not in UNIT or step_key == cover_key:
        return
    teammates=[metres(p) for j,(p,on) in enumerate(zip(s['ours'],s['ours_active'])) if on and j not in (0,actor,challenger)]
    behind=sum(p[0]<ball[0] and abs(p[1]-cover[1])<11 for p in teammates)
    return dict(actor=actor,challenger=challenger,rival=rival,side=side,step=step_key,cover=cover_key,
                distance=round(distance,2),challenger_gap=round(gap,2),rival_gap=round(enemy_gap,2),
                behind=behind,depth=round(depth,2),cover_gap=round(dist(pos,cover),2),
                target=[round(x,2) for x in landing],cover_point=[round(x,2) for x in cover])


def recent_challenge(rows,i):
    """Follow a loose ball back to the opponent or a brief intervening home touch."""
    s=rows[i]['state']
    if s['possession'][0]==1:return 'carrier'
    home=0
    for j in range(i-1,max(-1,i-17),-1):
        z=rows[j]['state']
        if z['score']!=s['score'] or z['mode']!='normal':break
        if z['possession'][0]==1:return 'deflection' if home else 'loose'
        if z['possession'][0]==0:
            home+=1
            if home>3:break


def offer(rows,i,key,config):
    if key not in UNIT and key not in ('5','r','R','x'):
        return
    s=rows[i]['state']; f=contest(s)
    if f is None:return
    source=recent_challenge(rows,i)
    if not source:return
    f['source']=source
    options=list(dict.fromkeys((key,f['step'],f['cover'])))
    if (s['steps_left'] + f['actor'])%2:options.reverse()
    labels={key:KEY_TO_ACTION[key].replace('_',' '),
            f['step']:KEY_TO_ACTION[f['step']].replace('_',' ')+' toward the projected ball',
            f['cover']:KEY_TO_ACTION[f['cover']].replace('_',' ')+' to cover the route to goal'}
    label='The ball is loose' if f['side']==-1 else f"Their #{f['rival']} has the ball"
    text=(f"{label}. Our #{f['challenger']} is {f['challenger_gap']:.1f} m from the ball. "
          f"@ #{f['actor']} is {f['distance']:.1f} m away, {f['cover_gap']:.1f} m from the covering position. "
          f"{f['behind']} other outfielders cover the inside channel behind the challenge. "
          f"Our goal is {f['depth']:.0f} m away. Score {s['score'][0]}-{s['score'][1]}. "
          +' | '.join(k+'='+labels[k] for k in options))
    return text,dict(original=key,options=options,**f)


def consider(rows,i,key,config):
    state = rows[i]['state']
    if state['possession'][0]==0:
        return
    if 'score_margin' in config and state['score'][0] - state['score'][1] != config['score_margin']:
        return
    if config.get('remember_ticks') and i and rows[i-1].get('second_defender'):
        from support_intent import followup
        if update := followup(rows, i, key, config['remember_ticks']):
            return update
    if any(r.get('second_defender') for r in rows[max(0,i-17):i]):
        return
    return offer(rows,i,key,config)
