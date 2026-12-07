"""Describe the defender's existing run at the instant a teammate loses possession."""
from math import dist, hypot

from delivery_approach import displacement
from hard_defense_rl import LABELS
from lead_reception import ahead, dot, unit
from short_pass_projection import projected
from shot_preparation import metres


def observations(state, plain, tag, model):
    actor, carrier = tag['actor'], tag['carrier']
    defender = metres(state['ours'][actor])
    rival = metres(state['theirs'][carrier])
    velocity = metres(state['ours_direction'][actor])
    their_velocity = metres(state['theirs_direction'][carrier])
    separation = unit(rival[0] - defender[0], rival[1] - defender[1])
    closing_speed = 10 * (dot(velocity, separation) - dot(their_velocity, separation))
    speed = 10 * hypot(*velocity)
    moving = 'nearly stationary' if speed < .5 else (
        f'moving {speed:.1f} m/s ({10*velocity[0]:+.1f} across, {10*velocity[1]:+.1f} down)')
    gap = dist(defender, rival)
    change = ('steady' if abs(closing_speed) < .5 else
              f'{"closing" if closing_speed > 0 else "widening"} at {abs(closing_speed):.1f} m/s')
    prefix = f'We just lost the ball. @ is {moving}. Gap to carrier {gap:.1f} m, {change}. '
    first = tag['options'][0] + '='
    header, _ = plain.split(first, 1)
    touch = projected(state, 'theirs', carrier, 6)
    goal = (-54.4, 0.)
    axis = unit(goal[0] - touch[0], goal[1] - touch[1])
    block = ahead(touch, axis, min(3.8, .6 * dist(touch, goal)))
    described = []
    for key in tag['options']:
        label = LABELS[key].replace('_', ' ')
        delta = displacement(state, key, 6, model)
        if delta is not None:
            end = ahead(defender, delta, 1)
            label += f', {dist(end,touch):.1f} m to carrier / {dist(end,block):.1f} m to block'
        described.append(f'{key}={label}')
    forecast = ('If their carrier keeps moving and you hold a direction for 0.6 s, '
                'estimated distances to him and to a point on his route to goal: ')
    return {'motion': prefix + plain, 'distances': prefix + header + forecast + ' | '.join(described)}
