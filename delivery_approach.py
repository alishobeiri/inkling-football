"""Estimate the short run a defender can actually make while keeping a proposed heading."""
from math import hypot

from lead_reception import dot
from passing_targets import held_key
from short_pass_projection import UNIT
from shot_preparation import metres


def movement(s,key):
    if key in UNIT:
        heading=key
    elif key in ('r','R','5'):
        heading=held_key(s)
    else:
        return
    if heading not in UNIT:
        return
    sprint=(key=='r' or (key!='R' and 'sprint' in s['sticky']))
    return heading,sprint


def vector(state,key):
    choice=movement(state,key)
    if not choice:
        return
    heading,sprint=choice
    u=UNIT[heading];v=(-u[1],u[0])
    speed=metres(state['ours_direction'][state['active']])
    forward,lateral=dot(u,speed),dot(v,speed)
    aligned=held_key(state)==heading
    # Reflect the transverse component so the model transfers across both touchlines.
    x=[1.,forward,abs(lateral),hypot(*speed),float(sprint),float(aligned),
       sprint*forward,sprint*abs(lateral),aligned*forward,aligned*abs(lateral)]
    return x,u,v,lateral


def displacement(state,key,steps,model):
    features=vector(state,key)
    if not features:return
    x,u,v,lateral=features
    ws=model[str(steps)]
    forward=sum(a*b for a,b in zip(x,ws[0],strict=True))
    across=(1 if lateral>=0 else -1)*sum(a*b for a,b in zip(x,ws[1],strict=True)) if abs(lateral)>.008 else 0.
    return (forward*u[0]+across*v[0],forward*u[1]+across*v[1])


def describe(rows,tick,text,tag,model):
    """Label the incumbent and compare short-run distances using only player-visible state."""
    from math import dist
    from lead_reception import ahead,unit
    from player_context import KEY_TO_ACTION
    s=rows[tick]['state'];forecast=rows[tag['start']]['cross_forecast']
    n=tag['actor'];target=forecast['target']
    if s['possession']==[1,tag['receiver']]:
        target=metres(s['theirs'][tag['receiver']])
    block=ahead(target,unit(-54.4-target[0],-target[1]),2.4)
    duration=3 if forecast['eta']-tag['age']<5 else 6
    pos=metres(s['ours'][n])
    header=text.split(tag['options'][0]+'=',1)[0]
    header+=f"@ is now {dist(pos,block):.1f} m from the block. If the chosen heading is held for {duration/10:.1f} s: "
    parts=[];distances={}
    for key in tag['options']:
        meaning='usual choice' if key==tag['original'] else 'alternative'
        if key=='w':
            label=f"{meaning}, request switch (game picks the shirt)"
        else:
            name=KEY_TO_ACTION[key].replace('_',' ')
            if key=='5' and held_key(s):
                name='keep held direction'
            label=f'{meaning}, {name}'
            d=displacement(s,key,duration,model)
            if d is not None:
                gap=dist((pos[0]+d[0],pos[1]+d[1]),block)
                distances[key]=round(gap,2)
                label+=f', about {gap:.1f} m from block'
        parts.append(f'{key}={label}')
    return header+' | '.join(parts),dict(tag,projected_distance_m=distances,horizon=duration)
