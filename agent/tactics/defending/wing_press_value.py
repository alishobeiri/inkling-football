"""Estimate the consequences of calling a press while a wide carrier still has the ball."""
from math import dist

import numpy as np

from before_the_cross import situation
from defensive_switch import SWITCH_RULES
from lead_reception import dot, unit
from opponent_receiver import weights
from passing_targets import held_key
from phase_controls import keys_for, options
from pressure_controls import PRESSURE_RULES
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT
from shot_preparation import metres

ARMS = ('usual','personal','teammate')
METRICS = ('regain','shot','delivered','ga','gf')
VALUE = np.array([1.,-1.5,-.6,-6.,6.])
BUTTON = {'personal':'c','teammate':'b'}
SYSTEM = ('We defend the goal to the left. You control @. Their winger has the ball and a runner inside. '
          'Compare the usual action with a short press before the delivery. A teammate call lets you keep '
          'your current run. Prefer keeping the line if pressure leaves the inside runner open. '
          'The percentages estimate outcomes over the next five seconds in similar replay positions. '
          +PRESSURE_RULES+' '+SWITCH_RULES+MENU_SUFFIX)


def features(s, info, original):
    carrier=info['carrier']
    velocity=metres(s['theirs_direction'][carrier])
    direction=UNIT.get(original) or UNIT.get(held_key(s)) or (0.,0.)
    me=metres(s['ours'][info['actor']])
    ball=metres(s['ball'])
    chase=unit(ball[0]-me[0],ball[1]-me[1])
    values=[info['own_gap'],info['mate_gap'],info['mate_gap']-info['own_gap'],
        info['inside_cover'],info['width'],info['goal_line_distance'],
        -velocity[1]*(1 if ball[1]>0 else -1),dot(direction,chase)]
    return np.asarray(values,dtype=np.float32)


def estimate(x, model, k):
    delta=(x-model['x'])/model['scale']
    distances=(delta*delta).sum(axis=1)
    idx=np.argpartition(distances,k-1)[:k]
    w=np.exp(-distances[idx]/max(.1,float(np.median(distances[idx]))))
    estimates=np.einsum('i,ijk->jk',w,model['outcomes'][idx])
    return (estimates+8*model['prior'])/(w.sum()+8.)


def alternative(estimates, threshold):
    gain=(estimates[1:]-estimates[0])@VALUE
    best=int(gain.argmax())
    if gain[best] >= threshold:
        return best+1


def release_briefing(rows,tick,original,controls):
    s=rows[tick]['state']
    # Personal and teammate pressure are sticky native controls. Inkling also gets the release choice.
    held=next(((kind,key) for kind,key in [('pressure','C'),('team_pressure','B')] if kind in s['sticky']),None)
    if held:
        kind,up=held
        for j in range(tick-1,-1,-1):
            tag=rows[j].get('wide_carrier_pressure')
            if tag and tag['phase']=='start' and rows[j]['reply']==tag['alternative']:
                break
        else:
            return
        start=rows[j]['state']
        if tick-j<6 and s['mode']=='normal' and s['possession']==start['possession'] and s['score']==start['score']:
            return
        actor='teammate' if up=='B' else 'personal'
        reason='The winger no longer has this attack' if s['mode']!='normal' or s['possession']!=start['possession'] else 'The short press has run its course'
        text=(f'{reason}. Our {actor} press is still held. {up}=release {actor} pressure and recover shape'
              f" | {original}={controls[original].replace('_',' ')}, keep pressure held")
        return text,dict(phase='release',original=original,alternative=up,options=[up,original],start=j)


def briefing(game,tick,original):
    rows=game['decisions']
    cfg=game['features']['wide_carrier_pressure']
    s=rows[tick]['state']
    controls=keys_for(*options(game['features']))
    if 'team_pressure' in s['sticky'] or 'pressure' in s['sticky']:
        return release_briefing(rows,tick,original,controls)
    if tick%3 or not (info:=situation(s)):
        return
    if any(r.get('wide_carrier_pressure',{}).get('phase')=='start' for r in rows[max(0,tick-15):tick]):
        return
    model=weights(cfg['path'],cfg['sha256'])
    estimates=estimate(features(s,info,original),model,cfg['neighbors'])
    pick=alternative(estimates,cfg['min_gain'])
    if pick is None:
        return
    name=ARMS[pick]
    press=BUTTON[name]
    keys=[original,press] if (tick+s['active'])%2 else [press,original]
    names={original:'usual '+controls[original].replace('_',' '),
           press:'press the winger with @' if name=='personal' else 'call a teammate to press while @ holds the current run'}
    def odds(v):
        return int(np.clip(round(float(v)*20)*5,0,100))
    lines=[]
    for key in keys:
        p=estimates[0 if key==original else pick]
        lines.append(f'{key}={names[key]} (win ball back {odds(p[0])}%, allow shot or header {odds(p[1])}%)')
    text=(f"Their #{info['carrier']} is wide with #{info['runner']} available inside. "
          f"@ #{info['actor']} is {info['own_gap']:.0f} m from the carrier, our #{info['mate']} is {info['mate_gap']:.0f} m away. "
          f"If #{info['mate']} leaves, the nearest remaining outfielder is {info['inside_cover']:.0f} m from the runner. "+
          ' | '.join(lines))
    return text,dict(phase='start',original=original,alternative=press,options=keys,carrier=info['carrier'],
        actor=info['actor'],mate=info['mate'],runner=info['runner'])


def reconsider(game,tick,original,choose):
    from outlet_pass_intent import pair
    if cue:=briefing(game,tick,original):
        text,tag=cue
        game['decisions'][tick]['wide_carrier_pressure']=tag
        return choose(pair(game['features']['wide_carrier_pressure']['system'],text))
    return original


def messages(game,tick):
    from outlet_pass_intent import pair
    saved=game['decisions'][tick]['wide_carrier_pressure']
    text,tag=briefing(game,tick,saved['original'])
    assert tag==saved
    return pair(game['features']['wide_carrier_pressure']['system'],text)
