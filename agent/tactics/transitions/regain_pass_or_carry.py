"""Compare an onside ground pass with an actual carrying direction at a pressured regain."""
from math import exp

from first_touch_danger import log_odds
from first_touch_kick import cues
from first_touch_lanes import carrying_lanes, offer
from pass_delivery_value import routes
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT
from shot_preparation import metres


SYSTEM = ('You control @, attacking right. Choose between playing this pass and carrying the ball. '
          'Consider the receiver after the pass, the space the carrier could use, and the danger '
          'if the opponent wins it. Choose the button that helps us win and protect our goal.' + MENU_SUFFIX)
FEATURES = ('time_remaining', 'goal_margin', 'clean_sheet', 'depth', 'wide', 'pressure', 'carry_space',
            'carry_gain', 'pass_gain', 'pass_lane', 'receiver_space', 'kick_chance', 'long_pass',
            'original_is_pass')


def opening(rows, t, original, model):
    if not 750 <= t <= 2700 or original not in (*UNIT, '5', 'p', 'l'):
        return
    base = offer(rows, t, original, None)
    if not base:
        return
    _, tag = base
    s = rows[t]['state']
    passes = routes(s)
    passing = original if original in ('p', 'l') else tag['ground']
    if passing not in passes:
        return
    route = passes[passing]
    if route['offside'] or route['features'][10] < 1.2 or route['features'][11] < 2.5:
        return
    carry = tag['run'] if original == passing else original
    heading = held_key(s) if carry == '5' else carry
    opponents = [i for i, on in enumerate(s['theirs_active']) if on]
    lane = carrying_lanes(s, opponents).get(heading)
    if lane is None:
        return
    x, y = metres(s['ours'][s['active']])
    inputs = cues(rows, t, passing)
    kick = 1 / (1 + exp(-log_odds(inputs, model)))
    goals, conceded = s['score']
    fields = [s['steps_left']/3000, max(-3,min(3,goals-conceded)), int(conceded==0), (54.4+x)/54.4,
              abs(y)/34, inputs[1]/4, min(10,lane['room'])/5, lane['gain']/4, route['gain']/30,
              min(10,route['features'][10])/5, min(20,route['features'][11])/10, kick,
              int(passing=='l'), int(original==passing)]
    options = [k for k in tag['options'] if k in (passing, carry)]
    assert len(options)==2 and original in options and len(fields)==len(FEATURES)
    return dict(original=original, passing=passing, carry=carry, options=options, x=fields,
                receiver=route['shirt'], heading=heading, actor=s['active'], rival=tag['rival'],
                score=s['score'], clock=t, depth=round(54.4+x,1), pressure=round(inputs[1],1),
                room=round(lane['room'],1), advance=round(lane['gain'],1), pass_gain=round(route['gain'],1),
                lane=round(route['features'][10],1), receiving_space=round(route['features'][11],1),
                kick_chance=round(kick,3))


def context(tag, forecast=None):
    gf, ga = tag['score']
    intro = (f"Minute {tag['clock']*90//3000}, score {gf}-{ga}. @ #{tag['actor']} just won the ball "
             f"{tag['depth']:.0f} m from our goal. Their #{tag['rival']} is {tag['pressure']:.1f} m away. ")
    if forecast:
        intro += forecast + ' '
    p, c = tag['passing'], tag['carry']
    labels = {p: (f"{KEY_TO_ACTION[p].replace('_',' ')} toward onside #{tag['receiver']}, "
                  f"{tag['pass_gain']:+.0f} m upfield, rival {tag['lane']:.1f} m from path and "
                  f"{tag['receiving_space']:.1f} m from receiver, estimated kick contact {tag['kick_chance']:.0%}"),
              c: (f"carry {KEY_TO_ACTION[tag['heading']].replace('_',' ')}, {tag['advance']:+.1f} m upfield, "
                  f"nearest rival {tag['room']:.1f} m from projected run")}
    return intro + ' | '.join(k+'='+labels[k] for k in tag['options'])
