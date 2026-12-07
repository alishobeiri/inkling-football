"""Compare movement buttons by their measured effect on sustained control after a challenge."""
from math import dist, hypot

from contested_touch_direction import observe
from lead_reception import ahead, dot, unit
from player_context import KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT

SYSTEM = ("You control @. Defend our left goal. Read the race for the loose or contested ball. "
          "Choose how to meet it so our team can keep control after contact. The held keys are one movement choice; "
          "a new direction changes the defender's approach. The estimate compares movements tested from identical positions."
          + MENU_SUFFIX)


def eligible(f):
    return f and (f['original'] in UNIT or f['original'] == '5')


def action_features(f, key):
    heading = f['head'] if key == '5' else key
    move = UNIT.get(heading, (0., 0.))
    moving = unit(*f['v'])
    speed = hypot(*f['v'])
    stride = min(.85, max(.35, speed + .18))
    velocity = tuple(.55 * v + .45 * stride * u for v, u in zip(f['v'], move))
    intercept = ahead(f['me'], velocity, f['eta'])
    next_step = ahead(intercept, move, .9)
    axes = [dot(move, f['toward']), dot(move, f['away']), dot(move, moving),
            dot(move, f['home']), min(5., dist(intercept, f['meet'])) / 3.,
            min(6., dist(next_step, f['enemy'])) / 4.,
            float(heading == f['head'] and heading is not None), float(key == '5'),
            float(key == f['original'])]
    context = [1., float(f['side'] == 1), f['gap'] / 5., f['room'] / 4., f['miss'] / 2.4,
               (f['eta'] - 1) / 2., min(1., speed), min(2., f['ball_speed']) / 2.,
               float(f['sprint']), dot(f['away'], f['toward'])]
    return [a * b for b in context for a in axes]


def rank(f, weights):
    values = {key: sum(a*b for a, b in zip(action_features(f, key), weights, strict=True))
              for key in dict.fromkeys((f['original'], *UNIT))}
    best = max(values, key=values.get)
    return best, values[best] - values[f['original']]


def offer(rows, tick, original, config):
    f = observe(rows[tick]['state'], original)
    if not eligible(f):
        return
    if any('first_touch_control' in r for r in rows[max(0, tick-60):tick]):
        return
    best, gain = rank(f, config['weights'])
    if best == original or gain < config['margin']:
        return
    keys = [original, best] if (tick + f['actor']) % 2 else [best, original]
    text = (f"@ #{f['actor']} is {f['gap']:.1f} m from the ball. Their #{f['rival']} "
            f"will be about {f['room']:.1f} m from the meeting point in {f['eta']/10:.1f} s. "
            f"Compared with the current approach, {KEY_TO_ACTION[best].replace('_', ' ')} "
            f"has the better estimated balance of our control versus theirs over the next half to one second. ")
    text += ' | '.join(f"{k}={KEY_TO_ACTION[k].replace('_', ' ')}" for k in keys)
    return text, dict(original=original, recommended=best, options=keys, actor=f['actor'],
                      rival=f['rival'], estimated_control_gain=round(gain, 5))
