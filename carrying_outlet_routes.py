"""Describe the passing lane created by a turn and the lane used by a pass at the held heading."""
import numpy as np

from pass_delivery_value import BUTTONS
from pass_release_routes import route
from passing_targets import held_key
from short_pass_projection import UNIT


def routes_for_actions(rows, tick, keys):
    s=rows[tick]['state']
    held=held_key(s)
    pending=None
    actor=s['active']
    for r in reversed(rows[max(0,tick-16):tick]):
        prev=r['state']
        if (prev['mode']!='normal' or prev['score']!=s['score'] or prev['active']!=actor
                or prev['possession'] not in ([0,actor],[-1,-1])):
            break
        k=r['reply']
        if k in (*BUTTONS,'s'):
            pending=k
            break
    cache={}
    records={}
    for k in keys:
        heading=k if k in UNIT else held
        power=k if k in BUTTONS else (pending if pending in BUTTONS else 'p')
        if (heading,power) not in cache:
            cache[heading,power]=route(s,heading,power) if heading in UNIT else None
        outlet=cache[heading,power]
        kind=0 if k in BUTTONS else 1 if k in UNIT else 2
        data=np.zeros((3,9))
        if outlet:
            data[kind]=[1, np.clip(outlet['gain']/30,-2,2), min(2,outlet['lane']/5),
                        min(2,outlet['room']/10),outlet['offside'],outlet['shirt']==0,
                        pending in BUTTONS, outlet['role'] in ('CF','AM'), k=='h' and outlet['gain']<0]
        records[k]=(data.ravel(),outlet)
    return records


def allowable_alternative(k, facts):
    return not (k=='h' and facts and (facts['gain']<0 or facts['shirt']==0))


def description(k, facts):
    if not facts:
        return ''
    target='our keeper' if facts['shirt']==0 else f"#{facts['shirt']}"
    if k in BUTTONS:
        action='possible pass to '
    elif k in UNIT:
        action='would face a possible outlet to '
    else:
        return ''
    risk=', possible offside' if facts['offside'] else ''
    advance=f"{abs(facts['gain']):.0f} m "+('back' if facts['gain']<0 else 'upfield')
    return (f", {action}{target} ({advance}, "
            f"opponent {facts['lane']:.0f} m from lane, {facts['room']:.0f} m from receiver{risk})")
