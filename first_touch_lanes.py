"""Present a forward carrying lane and an onside ground outlet at the first controlled regain."""
from math import dist
from action_availability import inactive_buttons
from pass_delivery_value import routes
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from short_pass_projection import UNIT,projected
from shot_preparation import metres


def carrying_lanes(s, opponents):
    origin = metres(s['ours'][s['active']])
    velocity = metres(s['ours_direction'][s['active']])
    lanes = {}
    for k,(ux,uy) in UNIT.items():
        room = 99.
        for step in (2,4,6):
            x = origin[0] + velocity[0] + (step-1)*.65*ux
            y = origin[1] + velocity[1] + (step-1)*.65*uy
            if abs(y)>34.4 or abs(x)>53.8:
                break
            room = min(room, *(dist((x,y), projected(s,'theirs',n,step)) for n in opponents))
        else:
            lanes[k] = dict(gain=x-origin[0], room=room)
    return lanes


def offer(rows,i,original,config):
    s=rows[i]['state']
    n=s['active']
    if i<1 or n<=0 or s['mode']!='normal' or s['ball'][0]>=0 or s['possession']!=[0,n]:
        return
    for j in range(i-1,max(-1,i-36),-1):
        prev=rows[j]['state']
        if prev['mode']!='normal' or prev['score']!=s['score']:return
        if prev['possession'][0]==-1:continue
        if prev['possession'][0]!=1:return
        break
    else:return
    head=held_key(s)
    if head not in UNIT or original in inactive_buttons(s):
        return
    opponents=[k for k,on in enumerate(s['theirs_active']) if on]
    gap,rival=min((dist(metres(s['ours'][n]),metres(s['theirs'][k])),k) for k in opponents)
    if gap>4:return
    lanes=carrying_lanes(s,opponents)
    forward=[k for k in ('6','9','3') if k in lanes]
    if not forward:return
    run=max(forward,key=lambda k:min(5,lanes[k]['room'])+.35*lanes[k]['gain'])
    passes=routes(s)
    ground={k:r for k,r in passes.items() if k in ('p','l') and not r['offside'] and
            r['features'][10] >= 1.2 and r['features'][11]>=2.5}
    if not ground:return
    kick=max(ground,key=lambda k:min(5,ground[k]['features'][10])+.4*min(8,ground[k]['features'][11])+
             .10*max(-20,min(25,ground[k]['gain'])))
    keys=list(dict.fromkeys([original,run,kick]))
    shift=(s['steps_left']+n)%len(keys)
    keys=keys[shift:]+keys[:shift]
    labels={}
    for k in keys:
        label=KEY_TO_ACTION[k].replace('_',' ')
        direction=head if k=='5' else k
        if direction in lanes:
            lane=lanes[direction]
            label+=f", carry {lane['gain']:+.1f} m upfield, rival {lane['room']:.1f} m from projected run"
        if k in passes:
            r=passes[k]
            label+=(f", possible #{r['shirt']}, {r['gain']:+.0f} m forward, rival "
                    f"{r['features'][10]:.1f} m from pass path and {r['features'][11]:.1f} m from receiver")
            if r['offside']:label+=", offside risk"
        labels[k]=label
    text=(f"@ #{n} just recovered the ball {(1+s['ball'][0])*54.4:.0f} m from our goal line. "
          f"Their #{rival} is {gap:.1f} m away. Current aim {KEY_TO_ACTION[head]}. "
          +' | '.join(k+'='+labels[k] for k in keys))
    return text,dict(original=original,options=keys,run=run,ground=kick,active=n,rival=rival)
