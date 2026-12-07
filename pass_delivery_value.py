"""Estimate the value of changing the pass button while keeping the current heading."""
from math import dist, hypot

from offside_attempt import initial_request
from onside_passing import POWER
from pass_release_routes import for_receiver
from passing_targets import held_key
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT, ranked_receivers
from shot_preparation import metres

BUTTONS = ('p', 'l', 'h')
NAMES = {'p':'short ground pass', 'l':'long ground pass', 'h':'lofted pass'}
SYSTEM = ('You control @ and attack right. Choose the pass that helps us score and protects our goal. '
          'The controller chooses a receiver using your heading and the pass button. Estimates come from '
          'replaying similar positions. Choose one displayed button.' + MENU_SUFFIX)


def eligible(rows, i, key):
    s = rows[i]['state']
    return key in BUTTONS and s['ball'][0] < 0 and held_key(s) in UNIT and initial_request(rows, i)


def routes(s):
    heading = held_key(s)
    x, y = metres(s['ball'])
    vx, vy = metres(s['ours_direction'][s['active']])
    rivals = [metres(p) for p, on in zip(s['theirs'], s['theirs_active']) if on]
    nearest = min(dist((x,y), q) for q in rivals)
    ux, uy = UNIT[heading]
    result = {}
    for k in BUTTONS:
        rankings = ranked_receivers(s, heading, 4, 54.4 * POWER[k])
        if len(rankings) < 2:
            continue
        first, other = rankings[:2]
        r = for_receiver(s, first[1], k)
        if not r:
            continue
        vec = [x, abs(y), nearest, ux, uy * (1 if y >= 0 else -1), vx*ux+vy*uy, hypot(vx,vy),
               int(s['active']==0), int('sprint' in s['sticky']), r['gain'], r['lane'], r['room'],
               dist((x,y),first[2]), int(r['shirt']==0), int(r['offside']), other[0]-first[0]]
        result[k] = dict(shirt=r['shirt'], gain=round(r['gain'],2), offside=r['offside'],
                         features=[round(float(v),4) for v in vec])
    return result


def estimates(route, heads):
    from math import exp
    from first_touch_danger import log_odds
    return {name: 1/(1+exp(-max(-30,min(30,log_odds(route['features'],head)))))
            for name,head in heads.items()}


def value(q):
    return q['touch'] - 1.5*q['loss'] + .5*q['advanced']


def compare(geom, key, model):
    if key not in geom:
        return
    estimates_by_key = {k:estimates(r,model['heads'][k]) for k,r in geom.items()
                        if k==key or (not r['offside'] and (k!='h' or r['gain']>=5 and r['shirt']!=0))}
    original = estimates_by_key[key]
    alternatives = [k for k,v in estimates_by_key.items() if k!=key and v['loss']<=original['loss']]
    if not alternatives:
        return
    alternative = max(alternatives,key=lambda k:value(estimates_by_key[k]))
    if value(estimates_by_key[alternative])-value(original) < model['cut']:
        return
    return alternative, estimates_by_key


def offer(rows,i,key,model):
    if not eligible(rows,i,key):
        return
    s=rows[i]['state']; geom=routes(s); choice=compare(geom,key,model)
    if not choice:return
    alt,pred=choice
    order=[key,alt] if (s['steps_left']+s['active'])%2 else [alt,key]
    def describe(k):
        r=geom[k];v=pred[k]
        return (f"{k}={NAMES[k]}, possible #{r['shirt']} ({r['gain']:+.0f} m upfield); "
                f"teammate touches pass {v['touch']:.0%}, lose ball in own half {v['loss']:.0%}, "
                f"advance 8 m {v['advanced']:.0%}")
    text=(f"@ #{s['active']}, {abs(metres(s['ball'])[0]):.0f} m inside our half. Score {s['score'][0]}-{s['score'][1]}. "
          'Five-second estimates at this heading. '+' | '.join(map(describe,order)))
    return text,dict(original=key,alternative=alt,options=order,receiver=geom[alt]['shirt'])
