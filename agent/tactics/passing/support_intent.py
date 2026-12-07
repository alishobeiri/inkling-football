"""Let Inkling reconsider its last covering decision as the challenge unfolds."""
from math import dist

from player_context import KEY_TO_ACTION
from second_defender import contest, recent_challenge
from short_pass_projection import UNIT
from shot_preparation import metres


def followup(rows, i, ordinary, limit):
    if i == 0 or ordinary not in (*UNIT, '5', 'x', 'r', 'R'):
        return
    previous = rows[i-1]
    tag = previous.get('second_defender')
    if not tag or previous['reply'] == tag['original']:
        return
    if 'intent' in tag:
        intent = tag['intent']
        age = tag['age'] + 1
        if previous['reply'] != tag[intent]:
            return
    else:
        intent = next((role for role in ('step','cover') if previous['reply']==tag[role]), None)
        age = 1
    if not intent or age > limit:
        return
    s = rows[i]['state']
    old = previous['state']
    if s['active'] != tag['actor'] or s['score'] != old['score'] or s['possession'][0] == 0:
        return
    current = contest(s)
    if not current or current['challenger'] != tag['challenger'] or current['rival'] != tag['rival']:
        return
    source = recent_challenge(rows,i)
    preferred = current[intent]
    if not source or preferred == ordinary:
        return
    n = current['actor']
    prior_target = tag['target' if intent == 'step' else 'cover_point']
    gain = dist(metres(old['ours'][n]),prior_target) - dist(metres(s['ours'][n]),prior_target)
    aim = 'meet the loose ball or ball carrier' if intent == 'step' else 'cover the route to goal'
    label = 'loose' if current['side']==-1 else f"with their #{current['rival']}"
    options = [ordinary, preferred]
    if (s['steps_left'] + n) % 2:
        options.reverse()
    labels = {ordinary:KEY_TO_ACTION[ordinary].replace('_',' '),
              preferred:KEY_TO_ACTION[preferred].replace('_',' ') + ' to continue that run'}
    text = (f"@ #{n} chose to {aim} {age/10:.1f} seconds ago. Last tick @ moved "
            f"{abs(gain):.1f} m {'toward' if gain>=0 else 'away from'} the previous target. "
            f"The ball is now {label}. Our #{current['challenger']} is {current['challenger_gap']:.1f} m away. "
            f"@ is {current['distance']:.1f} m from the ball. Continue the run or change your decision. "
            + ' | '.join(k+'='+labels[k] for k in options))
    return text, dict(original=ordinary,options=options,source=source,intent=intent,age=age,**current)
