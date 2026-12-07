"""Give the free-kick taker the space around the forward receiver and a nearby outlet."""
from math import dist

from home_free_kick import taker
from outlet_pass_intent import pair
from reassess_speed_after_braking import reconsider as speed
from sampling_protocol import BALANCED_SUFFIX
from shot_preparation import metres


GUIDE = ("You attack right. This is our free kick in our half. Compare the space around the short support "
         "and the midfielder in front. A loft gives opponents time to challenge the receiver. A ground ball "
         "can be intercepted along its route. Choose the delivery type now. Subsequent aim and movement "
         "can change the actual recipient."+BALANCED_SUFFIX)


def opening(rows,t,usual):
    if usual != "h" or rows[t]["state"]["score"][1]:
        return
    info = taker(rows,t)
    if not info:
        return
    s = rows[t]["state"]
    ball = metres(s["ball"])
    rivals = [metres(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    options = []
    for j,on in enumerate(s["ours_active"]):
        if not on or j in (0,s["active"]):
            continue
        p = metres(s["ours"][j])
        gain = p[0]-ball[0]
        width = abs(p[1]-ball[1])
        length = dist(p,ball)
        if length < 1:
            continue
        room = min(dist(p,o) for o in rivals)
        # Perpendicular distance only for opponents on the segment from ball to teammate.
        def gap(o):
            f = max(0., min(1.,sum((b-a)*(c-a) for a,b,c in zip(ball,p,o))/length**2))
            return dist(o,tuple(a+f*(b-a) for a,b in zip(ball,p)))
        options.append(dict(shirt=j, gain=gain, width=width, length=length, room=room, lane=min(map(gap,rivals))))
    forward = [p for p in options if 3<=p["gain"]<=18 and p["width"]<=8 and p["room"]<=8]
    if not forward:
        return
    front = min(forward,key=lambda p:(p["width"],p["length"]))
    short = [p for p in options if p!=front and p["length"]<=18 and p["room"]>front["room"]+2 and p["lane"]>=3]
    if not short:
        return
    outlet = min(short,key=lambda p:p["length"])
    def describe(p):
        return (f'#{p["shirt"]}, {p["length"]:.0f} m away, {p["gain"]:+.0f} m upfield, '
                f'{p["room"]:.0f} m of space and {p["lane"]:.0f} m clearance along the ground lane')
    text = (f'Our free kick. @ #{info["actor"]} is {info["depth"]:.0f} m from our goal line. '
            f'Forward option {describe(front)}. Nearby support {describe(outlet)}. '
            'h=loft the free kick | p=play the free kick along the ground')
    return dict(menu=text,forward=front["shirt"],outlet=outlet["shirt"],taker=info["actor"])


def reconsider(game,t,usual,choose):
    k = speed(game,t,usual,choose)
    event = opening(game["decisions"],t,k)
    if not event:
        return k
    pick = choose(pair(GUIDE,event["menu"]))
    if pick not in ("h","p"):
        raise ValueError("Unlisted free-kick button")
    game.setdefault("free_kick_choices",[]).append(dict(tick=t,original=k,key=pick,
         forward=event["forward"],outlet=event["outlet"]))
    return pick
