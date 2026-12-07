"""Rank the shirts GRF is likely to assign when switching after an own-half deflection."""
from math import dist, exp, hypot

from shot_preparation import metres


def candidates(s):
    """All features describe the current observation, including the current player's momentum."""
    ball = metres(s['ball'])
    vel = metres(s['ball_direction'])
    speed = hypot(*vel)
    direction = tuple(v / max(.01, speed) for v in vel)
    own = s['active']
    xs = {}
    for n, active in enumerate(s['ours_active']):
        if not active:
            continue
        pos = metres(s['ours'][n])
        motion = metres(s['ours_direction'][n])
        delta = (pos[0]-ball[0],pos[1]-ball[1])
        values = [float(n == own),float(n == 0),delta[0]/12,abs(delta[1])/12,
                  sum(a*b for a,b in zip(delta,direction))/12]
        for ticks in (0,3,7,12):
            target = tuple(x+v*min(ticks,10/max(.01,speed)) for x,v in zip(ball,vel))
            moving = tuple(x+ticks*v for x,v in zip(pos,motion))
            values.append(min(70.,dist(moving,target))/10)
            if ticks:
                values.append(min(70.,dist(pos,target))/10)
        xs[n] = values
    return xs


def probabilities(s, model):
    logits = {}
    for shirt, xs in candidates(s).items():
        z = [max(-5., min(5., (x-m)/v))
             for x,m,v in zip(xs,model['mean'],model['scale'],strict=True)]
        logits[shirt] = sum(a*b for a,b in zip(z,model['weights'],strict=True))
    peak = max(logits.values())
    weights = {n:exp(x-peak) for n,x in logits.items()}
    total = sum(weights.values())
    return {n:w/total for n,w in weights.items()}
