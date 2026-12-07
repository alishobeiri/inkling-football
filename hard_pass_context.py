"""Describe where each hard-game pass option could go at the currently held heading."""
from pass_release_routes import route
from passing_targets import held_key
from short_pass_projection import UNIT

PASS_NAMES = {'p': 'short ground pass', 'l': 'long ground pass', 'h': 'lob'}


def show_routes(text, state, tag):
    heading = held_key(state)
    if state['possession'] != [0, state['active']] or heading not in UNIT:
        return text, {}
    forecasts = {}
    for key in tag['options']:
        if key not in PASS_NAMES:
            continue
        estimate = route(state, heading, key)
        if estimate is None:
            continue
        forecasts[key] = estimate
        gain = estimate['gain']
        change = f'{abs(gain):.0f} m ' + ('back toward our goal' if gain < 0 else 'upfield')
        receiver = 'our keeper' if estimate['shirt'] == 0 else f"#{estimate['shirt']}"
        detail = (f"{PASS_NAMES[key]}, current aim could reach {receiver}, {change}, "
                  f"nearest defender at reception about {estimate['room']:.0f} m")
        if estimate['offside']:
            detail += ', may be offside at the kick'
        marker = key + '='
        start = text.index(marker) + len(marker)
        end = text.index(' (', start)
        text = text[:start] + detail + text[end:]
    return text, forecasts


def show_outcomes(text, rows, tick, tag, model):
    from offside_attempt import initial_request
    from pass_delivery_value import BUTTONS, estimates, routes
    from pass_recipient_forecast import recipients
    s = rows[tick]['state']
    n = s['active']
    keys = [k for k in tag['options'] if k in BUTTONS]
    if not keys or not n or s['ball'][0] >= 0 or s['possession'] != [0,n] or held_key(s) not in UNIT:
        return text, {}
    if not initial_request(rows, tick):
        for i in range(tick-1, max(-1,tick-17), -1):
            r = rows[i]
            z = r['state']
            if z['active'] != n or z['score'] != s['score'] or z['mode'] != 'normal' or z['possession'] not in ([0,n],[-1,-1]):
                break
            if r.get('reply') in (*BUTTONS,'s'):
                name = PASS_NAMES.get(r['reply'], 'shot')
                return (f'@ requested a {name} {(tick-i)/10:.1f} s ago and still has the ball. '
                        'The kick may be winding up. ' + text), dict(pending=tick-i)
        return text, {}
    geometry = routes(s)
    forecasts = {}
    for key in keys:
        if key not in geometry:
            continue
        chances = estimates(geometry[key], model['outcomes'][key])
        ranked = recipients(s, key, model['teammate'][BUTTONS.index(key)])
        (first, a), (second, b) = ranked[:2]
        forecasts[key] = dict(chances=chances, top=[a,b], conditional=[first,second])
        start = text.index(key+'=')+2
        end = text.index(' (', start)
        names = ['keeper' if shirt==0 else '#'+str(shirt) for shirt in (a,b)]
        detail = (f"{PASS_NAMES[key]}, over 5 s teammate touches it {chances['touch']:.0%}, "
                  f"own-half loss {chances['loss']:.0%}, advance 8 m {chances['advanced']:.0%}. "
                  f"If a teammate receives, {names[0]} {first:.0%} or {names[1]} {second:.0%}")
        text = text[:start]+detail+text[end:]
    return text, forecasts
