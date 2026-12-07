"""Compare one high-readiness progressive outlet per match and attribute its final-whistle return."""
from math import exp
from defensive_switch import SWITCH_RULES
from first_touch_danger import log_odds
from first_touch_kick import cues
from first_touch_lanes import offer as lanes
from pass_delivery_value import routes
from sampling_protocol import MENU_SUFFIX

SYSTEM=('You control @ and attack right. Compare the current action with an onside ground outlet that advances '
        'play. Check whether @ can get the kick away and whether the receiver has space. Choose the action '
        'you expect to produce the better match result. '+SWITCH_RULES+MENU_SUFFIX)


def offer(rows,t,original,config):
    p=lanes(rows,t,original,None)
    if not p:return
    text,tag=p;ground=tag['ground']
    if ground==original:return
    s=rows[t]['state'];route=routes(s)[ground]
    if route['gain']<8 or route['features'][10]<1.5 or route['features'][11]<3:return
    probability=1/(1+exp(-log_odds(cues(rows,t,ground),config['kick'])))
    if probability<config['minimum_contact']:return
    if any('first_progressive_regain' in r for r in rows[:t]):return
    ks=tag['options'];header,rest=text.split(ks[0]+'=',1)
    choices=[(k,v) for k,v in zip(ks,(ks[0]+'='+rest).split(' | '),strict=True) if k in (ground,original)]
    message=header+f"On similar first touches this ground-pass request makes kicking contact {probability:.0%} of the time. "
    return message+' | '.join(v for _,v in choices),dict(original=original,alternative=ground,
        receiver=route['shirt'],gain=route['gain'],contact=round(probability,5),options=[k for k,_ in choices])
