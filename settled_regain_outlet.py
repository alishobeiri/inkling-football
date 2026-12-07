"""Score alternative first buttons once a pressured outfielder has held a regained ball."""
from math import dist,hypot

from action_availability import inactive_buttons
from pass_delivery_value import routes
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT
from shot_preparation import metres


def opening(rows,i,original):
    if i<6:return
    s=rows[i]['state']
    n=s['active']
    if n<=0 or s['mode']!='normal' or s['ball'][0]>=0 or s['possession']!=[0,n]:return
    z=rows[i-4]['state']
    if any(q['state']['possession']!=[0,n] or q['state']['mode']!='normal' for q in rows[i-4:i]):return
    if rows[i-5]['state']['possession']==[0,n]:return
    for j in range(i-5,max(-1,i-40),-1):
        old=rows[j]['state']
        if old['mode']!='normal' or old['score']!=s['score']:return
        if old['possession'][0]==-1:continue
        if old['possession'][0]!=1:return
        break
    else:return
    me=metres(s['ours'][n]);ball=metres(s['ball'])
    gap,rival=min((dist(metres(p),me),h) for h,(p,on) in enumerate(zip(s['theirs'],s['theirs_active'])) if on)
    if gap>4.0:return
    them=metres(s['theirs'][rival]);vel=metres(s['ours_direction'][n])
    enemy=tuple((p-q)/max(.01,gap) for p,q in zip(them,me))
    toward=sum(p*q for p,q in zip(enemy,vel))/max(.01,hypot(*vel))
    exposed=sum((x-y)*q for x,y,q in zip(ball,me,enemy))
    return dict(shirt=n,rival=rival,gap=round(gap,2),depth=round((1+s['ball'][0])*54.4,2),
                toward_rival=round(toward,3),ball_toward_rival_m=round(exposed,3),
                original=original,recent=''.join(r['reply'] for r in rows[i-4:i]))


def inputs(state,tag):
    n=tag['shirt']
    origin=metres(state['ours'][n])
    rival=metres(state['theirs'][tag['rival']])
    gap=max(.05,dist(origin,rival))
    axis=tuple((b-a)/gap for a,b in zip(origin,rival))
    speed=metres(state['ours_direction'][n])
    mag=max(.05,hypot(*speed))
    heading=held_key(state)
    available=routes(state) if heading in UNIT else {}
    blocked=inactive_buttons(state)
    steps=(*UNIT,'5','p','l','r','R','d','D','x')
    legal={k for k in steps if k not in blocked}
    # Preserve the incumbent even if it was a loft or a clearance.
    legal.add(tag['original'])
    for k in ('p','l'):
        if k!=tag['original'] and (k not in available or available[k]['offside']):
            legal.discard(k)
    vectors={}
    for k in sorted(legal):
        ux,uy=UNIT.get(k,UNIT.get(heading,(0,0)))
        turning=k in UNIT
        ground=k in ('p','l')
        toggle=k in ('r','R','d','D')
        body=(ux*speed[0]+uy*speed[1])/mag
        enemy=ux*axis[0]+uy*axis[1]
        route=available.get(k)
        x=[float(k==tag['original']),float(k==tag['recent'][-1]),float(turning),float(ground),float(toggle),
           *[float(k==v) for v in ('p','l','5','r','R','d','D','x','h','s')],
           ux*turning, body*turning, enemy*turning, enemy*turning*tag['ball_toward_rival_m'],
           body*turning*tag['toward_rival'],enemy*turning*gap/4, ux*turning*tag['depth']/55,
           float(ground and any(c in 'plhs' for c in tag['recent'])),ground*gap/4,
           ground*tag['ball_toward_rival_m'],ground*tag['toward_rival'],toggle*tag['toward_rival'],
           0 if not route else route['gain']/40,0 if not route else min(15,route['features'][10])/10,
           0 if not route else min(15,route['features'][11])/10]
        vectors[k]=x
    return vectors


def ranking(vectors,model):
    return {k:sum(w*x/s for w,x,s in zip(model['weights'],xs,model['scale'],strict=True)) for k,xs in vectors.items()}


def secure_pass(vectors,original,model):
    choices={}
    for button in ('p','l'):
        if button==original or button not in vectors:
            continue
        z=[(new-old)/scale for new,old,scale in zip(vectors[button],vectors[original],model['scale'],strict=True)]
        outlet,loss,progress=(sum(a*b for a,b in zip(w,z,strict=True)) for w in model['weights'])
        if outlet>=model['minimum_outlet_gain'] and loss<=model['maximum_added_loss']:
            choices[button]=outlet-1.5*loss+.15*progress
    return max(choices,key=choices.get) if choices else None


SYSTEM = ('@ has just kept the ball after winning a challenge in our own half. We attack right. '
          'Use a teammate or carry clear of the pursuer. Compare the available buttons against '
          'the previous hard-match replays. Choose one button.'+MENU_SUFFIX)


def offer(rows,i,original,model):
    tag=opening(rows,i,original)
    if not tag:
        return
    s=rows[i]['state']
    vectors=inputs(s,tag)
    if 'secure_heads' in model:
        alternative=secure_pass(vectors,original,model['secure_heads'])
        if alternative is None:
            return
    else:
        q=ranking(vectors,model)
        alternative=max(q,key=q.get)
        if alternative==original or q[alternative]-q[original]<model['threshold']:
            return
    heading=held_key(s)
    passes=routes(s) if heading in UNIT and ({original,alternative} & {'p','l','h'}) else {}
    labels={}
    for k in (original,alternative):
        name=KEY_TO_ACTION[k].replace('_',' ')
        if k=='5':
            name='maintain current movement'
        elif k in UNIT and UNIT[k][0] < -.6:
            name+=' toward our goal line'
        if k in passes:
            route=passes[k]
            if model.get('receiver_heads'):
                from pass_delivery_value import BUTTONS
                from pass_recipient_forecast import recipients
                likely=recipients(s,k,model['receiver_heads'][BUTTONS.index(k)])
                (chance,first),(_,second)=likely[:2]
                if chance >= .70:
                    name+=f", likely #{first} if completed"
                else:
                    name+=f", uncertain receiver (most likely #{first} or #{second})"
            else:
                name+=f", possible #{route['shirt']} ({route['gain']:+.0f} m upfield)"
        labels[k]=name
    order=[original,alternative]
    if (s['steps_left']+tag['shirt'])%2:
        order.reverse()
    grip=tag['ball_toward_rival_m']
    side=('between @ and the pursuer' if grip>.25 else 'on the far side of @ from the pursuer' if grip<-.25
          else 'roughly alongside @ across the direction of pressure')
    text=(f"@ #{tag['shirt']} has held the regain for five ticks. Their #{tag['rival']} is "
          f"{tag['gap']:.1f} m away. The ball is {side}, {abs(tag['depth']):.0f} m from our goal line. "
          f"Similar replays favored {labels[alternative]}. "
          +' | '.join(k+'='+labels[k] for k in order))
    return text,dict(**tag,alternative=alternative,options=order)
