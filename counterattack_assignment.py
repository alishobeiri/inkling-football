"""Choose who to close or cover immediately after a dangerous turnover."""
from math import dist
from counterattack_exposure import cover,threat
from defensive_switch import SWITCH_RULES
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import projected
from shot_preparation import metres
from tactical_context import direction

SYSTEM=('You control @ and defend the goal on the left. We just lost the ball. If a teammate can reach '
        'the carrier first, protect the inside pass or stay goal-side of the runner. If you can reach the ball '
        'first, close its next touch; leave cover behind the challenge. Reassess when the opponent turns or passes. '
        'Choose one button.'+MENU_SUFFIX)
GOAL=(-54.4,0.)
SWITCH_SYSTEM=SYSTEM.removesuffix(MENU_SUFFIX)+' '+SWITCH_RULES+MENU_SUFFIX


def instruction(config,tag):
    return config['switch_system'] if 'w' in tag['options'] and 'switch_system' in config else config['system']


def new_turnover(rows,i):
    s=rows[i]['state']
    for j in range(i-1,max(-1,i-51),-1):
        z=rows[j]['state']
        if z['mode']!='normal' or z['score']!=s['score']:return False
        if z['possession'][0]>=0:return z['possession'][0]==0
    return False


def blocking_point(p,metres_ahead):
    length=max(.1,dist(p,GOAL))
    share=min(.65,metres_ahead/length)
    return tuple(a+(b-a)*share for a,b in zip(p,GOAL))


def runner_option(s,actor,carrier,ball,me):
    defenders=[(j,projected(s,'ours',j,4)) for j,on in enumerate(s['ours_active']) if on and j]
    line=min(0,metres(s['ball'])[0],sorted(metres(p)[0] for p,on in zip(s['ours'],s['ours_active']) if on)[1])
    options=[]
    for j,on in enumerate(s['theirs_active']):
        if not on or j in (0,carrier) or metres(s['theirs'][j])[0] < line-.05:continue
        p=projected(s,'theirs',j,5)
        if not 4<=dist(ball,p)<=26 or p[0]>ball[0]+1 or abs(p[1])>20:continue
        protect=blocking_point(p,2.8)
        distance=dist(me,protect)
        other=min((dist(q,protect) for n,q in defenders if n!=actor),default=99.)
        if distance>14 or other+1.5<distance:continue
        urgency=dist(ball,GOAL)-dist(p,GOAL)+min(8,other)*.65-distance*.25
        options.append((urgency,j,protect,distance))
    return max(options) if options else None


def offer(rows,i,original,config):
    s=rows[i]['state'];side,carrier=s['possession'];actor=s['active']
    if i<1 or s['mode']!='normal' or side!=1 or carrier<=0 or actor<=0:return
    previous=rows[i-1].get('counterattack_assignment')
    continuing=(previous is not None and previous['age']<config['follow_ticks'] and
                previous['actor']==actor and previous['carrier']==carrier and
                rows[i-1]['reply']!=previous['original'] and rows[i-1]['state']['score']==s['score'])
    if not continuing and not new_turnover(rows,i):return
    ball=metres(s['ball'])
    facts=cover(s,ball)
    goal,box=threat(facts,config['model'])
    if not continuing and box<config['risk_cut']:return
    me=projected(s,'ours',actor,2);touch=projected(s,'theirs',carrier,3)
    gap=dist(me,touch)
    helpers=[(dist(projected(s,'ours',j,2),touch),j) for j,on in enumerate(s['ours_active']) if j and j!=actor and on]
    if not helpers or gap>23:return
    gap_other,helper=min(helpers)
    inside=blocking_point(touch,4.2)
    runner=runner_option(s,actor,carrier,touch,me) if gap_other+1<gap and gap_other<8 else None
    if runner:
        _,rival,inside,_=runner
        role=f'stay goal-side of their #{rival}'
    else:
        rival=None;role=f'block the route from #{carrier} to our goal'
    tackle=direction(touch,me)
    shield=direction(inside,me) if dist(me,inside)>1.2 else ('x' if held_key(s) else '5')
    labels={original:KEY_TO_ACTION.get(original,'switch').replace('_',' ')}
    labels[tackle]=KEY_TO_ACTION[tackle].replace('_',' ')+f', close their #{carrier}'
    labels[shield]=KEY_TO_ACTION[shield].replace('_',' ')+', '+role
    if tackle==shield:
        labels[shield]=KEY_TO_ACTION[shield].replace('_',' ')+f', close #{carrier} while moving to '+role
    if len(labels)<2:return
    keys=list(labels)
    offset=(s['steps_left']+actor)%len(keys)
    keys=keys[offset:]+keys[:offset]
    age=previous['age']+1 if continuing else 0
    before=('The opponent still has the ball. ' if age else 'They just intercepted. ')
    message=(before+f"@ #{actor} is {gap:.1f} m from their #{carrier}'s next touch. Our #{helper} is "
             f"{gap_other:.1f} m from it. Outfield cover on the direct route to goal: {facts['narrow']}. "
             f"Similar turnovers reached our box {box:.0%} of the time. "
             +' | '.join(k+'='+labels[k] for k in keys))
    return message,dict(original=original,options=keys,actor=actor,carrier=carrier,age=age,runner=rival,
                        close=tackle,screen=shield,helper=helper,box_risk=round(box,5),goal_risk=round(goal,5))
