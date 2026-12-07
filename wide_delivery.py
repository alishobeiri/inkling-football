"""Recognize an incoming ball played from wide in our defensive third."""
from math import copysign, dist, hypot

from defensive_switch import SWITCH_RULES
from lead_reception import ahead, unit
from outlet_pass_intent import pair
from passing_targets import held_key
from phase_controls import options
from player_context import KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from shot_preparation import metres
from tactical_context import direction


def release(rows, tick):
    if not tick:
        return
    prev, s = rows[tick-1]['state'], rows[tick]['state']
    if s['mode'] != 'normal' or s['score'] != prev['score'] or s['possession'][0] != -1:
        return
    origin = metres(prev['ball'])
    if origin[0] > -15 or abs(origin[1]) < 9:
        return
    now = metres(s['ball_direction'])
    if copysign(1, origin[1]) * now[1] > -.60:
        return
    previous = metres(prev['ball_direction'])
    if hypot(*now) < .85 or dist(now, previous) < .38:
        return
    corner = prev['mode'] == 'corner' and origin[0] < -45
    # Corner takers can lose the set-piece flag one frame before the ball moves.
    if not corner and prev['possession'][0] == -1:
        corner = origin[0] < -45 and abs(origin[1]) > 26 and any(
            row['state']['mode']=='corner' and row['state']['ball'][0]<0 for row in rows[max(0,tick-4):tick])
    if not corner and (prev['mode'] != 'normal' or prev['possession'][0] != 1):
        return
    return dict(corner=corner, kicker=None if corner else prev['possession'][1])


def landing_features(s, index, eta):
    from running_ball import ball_at
    side = 'ours' if index < 11 else 'theirs'
    n = index % 11
    player = metres(s[side][n])
    movement = metres(s[side+'_direction'][n])
    ball = metres(s['ball'])
    velocity = metres(s['ball_direction'])
    projected = tuple(v*54.4 for v in ball_at(s,eta))
    sign = 1 if ball[1] >= 0 else -1
    lead = min(eta, 6)
    return [1., projected[0]-player[0], (projected[1]-player[1])*sign,
            movement[0]*lead,movement[1]*lead*sign,
            velocity[0]*eta,velocity[1]*eta*sign,
            eta/10.,s['ball'][2],s['ball_direction'][2]]


def forecast(s, info, cfg):
    import numpy as np
    from opponent_receiver import weights
    from running_ball import UNCLAIMED, encode, predictions
    model=weights(cfg['path'],cfg['sha256'])
    kicker=info['kicker'] if info['kicker'] is not None else -20
    x,mask=encode(s,0,kicker)
    p,t=predictions(x,mask,model)
    top=int(p.argmax())
    if top==UNCLAIMED:
        return dict(index=top,probability=float(p[top]))
    eta=float(t[top])
    pos=metres(s['ours' if top<11 else 'theirs'][top%11])
    offset=np.asarray(landing_features(s,top,eta))@model['landing']
    target=[pos[0]+float(offset[0]), pos[1]+float(offset[1])*(1 if s['ball'][1]>=0 else -1)]
    return dict(index=top,probability=float(p[top]),eta=eta,target=target)


SYSTEM = ("You control @ and defend the left goal. An opponent has played an inward ball from wide. "
          "Protect the space between the likely receiver and our goal. Check who is already covering "
          "before moving or switching. Reassess when control changes. "+SWITCH_RULES+MENU_SUFFIX)


def plan(rows,tick,cfg):
    s=rows[tick]['state']
    if s['score'][1] or not (f:=release(rows,tick)):
        return
    pred=forecast(s,f,cfg)
    index=pred['index']
    if not 11<index<22 or index-11==f['kicker'] or pred['probability']<cfg['confidence'] or pred['eta']<3:
        return
    x,y=pred['target']
    if not -55<x<-23 or abs(y)>20:
        return
    return dict(receiver=index-11,eta=round(pred['eta'],2),target=[round(x,2),round(y,2)],
                confidence=round(pred['probability'],3),corner=f['corner'])


def context(rows,tick,original,can_switch):
    s=rows[tick]['state']; actor=s['active']
    if not actor or s['score'][1] or s['mode']!='normal' or s['possession'][0]==0:
        return
    if original not in KEY_TO_ACTION and original!='w':
        return
    for start in range(tick,max(-1,tick-29),-1):
        q=rows[start]
        if q['state']['mode']!='normal' or q['state']['score']!=s['score'] or q['state']['possession'][0]==0:
            return
        if prediction:=q.get('cross_forecast'):
            break
    else:
        return
    age=tick-start
    receiver=prediction['receiver']
    eta=prediction['eta']-age
    possession=s['possession']
    their_touches=[r['state']['possession'][1] for r in rows[start:tick+1] if r['state']['possession'][0]==1]
    if eta < -3 or any(shirt!=receiver for shirt in their_touches):
        return
    if their_touches and possession[0]!=1:
        return
    if age and s['active']==rows[tick-1]['state']['active'] and age%3:
        return
    target=prediction['target']
    if possession==[1,receiver]:
        target=metres(s['theirs'][receiver])
    else:
        # If the ball has already travelled away from the expected target, the initial read is stale.
        ball=metres(s['ball']);v=metres(s['ball_direction'])
        if age>2 and (target[0]-ball[0])*v[0]+(target[1]-ball[1])*v[1] < -1.:
            return
    home=unit(-54.4-target[0],-target[1])
    block=ahead(target,home,2.4)
    gaps={}
    for j,on in enumerate(s['ours_active']):
        if on and j:
            p=metres(s['ours'][j]);vel=metres(s['ours_direction'][j])
            gaps[j]=dist(ahead(p,vel,max(1.,min(3.,eta))),block)
    mate=min((j for j in gaps if j!=actor),key=gaps.get)
    if (gaps[mate]<2.3 and gaps[actor]>4) or min(gaps.values())>16:
        return
    me=ahead(metres(s['ours'][actor]),metres(s['ours_direction'][actor]),2.)
    wanted=direction(block,me) if dist(me,block)>1.2 else ('x' if held_key(s) else '5')
    switch=(can_switch and gaps[actor]>8 and gaps[actor]-gaps[mate]>4 and gaps[mate]<8 and
            not any(r.get('reply')=='w' for r in rows[max(0,tick-6):tick]))
    if switch:
        wanted='w'
    elif wanted==held_key(s) and gaps[actor]>4.5 and eta>=4 and 'sprint' not in s['sticky']:
        wanted='r'
    if wanted==original:
        return
    labels=lambda key: 'switch defender' if key=='w' else KEY_TO_ACTION[key].replace('_',' ')
    keys=[original,wanted] if (tick+actor)%2 else [wanted,original]
    event='corner' if prediction['corner'] else 'cross'
    if possession==[1,receiver]:
        flight=f"Their #{receiver} has received the {event}."
    else:
        flight=(f"Their {event} is coming inside. Their #{receiver} is the likely first touch in "
                f"{max(0,eta)/10:.1f} s ({prediction['confidence']:.0%} at release).")
    text=(f"{flight} The shooting lane is {dist(target,(-54.4,0)):.0f} m from our goal. "
          f"At current speed, @ #{actor} will be {gaps[actor]:.0f} m from the blocking position "
          f"and our #{mate} will be {gaps[mate]:.0f} m away. ")
    text+=' | '.join(f"{k}={labels(k)}"+(' to cover the shooting lane' if k==wanted and k!='w' else '') for k in keys)
    return text,dict(original=original,options=keys,receiver=receiver,actor=actor,mate=mate,
                     recommended=wanted,start=start,age=age)


def briefing(game,tick,original):
    features=game['features']
    rows=game['decisions']
    cue=context(rows,tick,original,options(features)[1])
    if cue and (model:=features['defend_wide_delivery'].get('approach_model')):
        from delivery_approach import describe
        return describe(rows,tick,*cue,model)
    return cue


def reconsider(game,tick,original,choose):
    rows=game['decisions'];cfg=game['features']['defend_wide_delivery']
    if info:=plan(rows,tick,cfg):
        rows[tick]['cross_forecast']=info
    if update:=briefing(game,tick,original):
        text,tag=update
        rows[tick]['defend_wide_delivery']=tag
        return choose(pair(cfg['system'],text))
    return original


def messages(game,tick):
    rows=game['decisions'];cfg=game['features']['defend_wide_delivery'];saved=rows[tick]['defend_wide_delivery']
    text,tag=briefing(game,tick,saved['original'])
    assert tag==saved
    return pair(cfg['system'],text)
