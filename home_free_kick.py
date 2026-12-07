"""Identify our outfield taker at the start of a free kick in our half."""
from math import dist

from passing_targets import held_key
from pass_delivery_value import BUTTONS, NAMES
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT
from shot_preparation import metres
import numpy as np

METRICS=('secured','advanced','own_half_loss','their_box_entry','goals_for','goals_against')
UTILITY=np.array([.25,.15,-.4,-.2,1.,-1.5])
SYSTEM=('You take a free kick in our half. Choose the kick that helps us progress and protects our goal. '
        'A teammate needs time to control the ball after it arrives. Use what happened on similar free kicks. '
        'Keep a useful long pass when it safely beats the press. Choose one displayed button.'+MENU_SUFFIX)


def taker(rows,tick):
    s=rows[tick]['state']
    n=s['active']
    if s['mode']!='free_kick' or not n or s['ball'][0]>=0 or (tick and rows[tick-1]['state']['mode']=='free_kick'):
        return
    ball=metres(s['ball'])
    ours=min((dist(metres(p),ball),j) for j,(p,on) in enumerate(zip(s['ours'],s['ours_active'])) if on)
    rivals=[metres(p) for p,on in zip(s['theirs'],s['theirs_active']) if on]
    gap=min(dist(p,ball) for p in rivals)
    if ours[1]!=n or ours[0]>4 or gap<6:
        return
    return dict(actor=n,heading=held_key(s),depth=round(54.4+ball[0],2),width=round(abs(ball[1]),2),
                nearest_rival=round(gap,2))


def geometry(s,info):
    ball=metres(s['ball'])
    face=1 if ball[1]>=0 else -1
    n=info['actor']
    here=metres(s['ours'][n])
    ux,uy=UNIT.get(info['heading'],(0.,0.))
    rivals=[metres(p) for p,on in zip(s['theirs'],s['theirs_active']) if on]
    teammates=[metres(p) for j,(p,on) in enumerate(zip(s['ours'],s['ours_active'])) if j and j!=n and on]
    short=sorted(teammates,key=lambda p:dist(p,ball))[:2]
    v=[info['depth']/30,info['width']/20,info['nearest_rival']/12,ux,uy*face,
       (ball[0]-here[0])/3,(ball[1]-here[1])*face/3]
    for i in range(2):
        if i<len(short):
            x,y=short[i]
            v.extend([(x-ball[0])/20,(y-ball[1])*face/20,min(dist((x,y),q) for q in rivals)/10])
        else:
            v.extend([0.,0.,0.])
    return v


def estimates(s,info,cfg):
    x=np.array(geometry(s,info))
    scale=np.array(cfg['scale'])
    distances=np.sum(((np.array(cfg['x'])-x)/scale)**2,axis=1)
    ix=np.argsort(distances,kind='stable')[:cfg['neighbors']]
    weight=1/(1+distances[ix]/max(1.,np.median(distances[ix])))
    outcomes=np.asarray(cfg['outcomes'])
    return (np.tensordot(weight,outcomes[ix],axes=(0,0))+5*outcomes.mean(axis=0))/(weight.sum()+5)


def option(usual,q,margin):
    if usual not in BUTTONS:
        return usual
    base=BUTTONS.index(usual)
    j=max((base,0,1),key=lambda i:q[i]@UTILITY)
    return BUTTONS[j] if (q[j]-q[base])@UTILITY>margin else usual


def menu(rows,tick,usual,cfg):
    if usual not in BUTTONS or not (info:=taker(rows,tick)):
        return
    q=estimates(rows[tick]['state'],info,cfg)
    other=option(usual,q,cfg['margin'])
    if other==usual:
        return
    order=[usual,other] if (tick+info['actor'])%2 else [other,usual]
    def label(k):
        secure,advance,loss=q[BUTTONS.index(k)][:3]
        return (f"{k}={NAMES[k]}, teammate controls it for 0.5 s {secure:.0%}, "
                f"advance 8 m under control {advance:.0%}, lose it in our half {loss:.0%}")
    text=(f"Our free kick. @ #{info['actor']} is {info['depth']:.0f} m from our goal line. "
          f"Nearest opponent {info['nearest_rival']:.0f} m. Eight-second estimates from similar restarts. "
          +" | ".join(label(k) for k in order))
    return text,dict(original=usual,alternative=other,options=order)
