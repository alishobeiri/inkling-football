"""Read an opponent's central run while the controlled defender is recovering from behind."""
from math import dist

from delivery_approach import displacement
from hard_defense_rl import LABELS
from lead_reception import ahead, unit
from opponent_receiver import probabilities, weights
from passing_targets import held_key
from short_pass_projection import UNIT, projected
from shot_preparation import metres
from switch_forecast import encode
from tactical_context import direction


def approaching(rows,t):
    s=rows[t]['state']
    side,carrier=s['possession']
    actor=s['active']
    if (t<2 or t%3 or s['mode']!='normal' or s['score'][1] or side!=1 or carrier<1 or not actor):
        return
    ball=metres(s['theirs'][carrier])
    me=metres(s['ours'][actor])
    depth=ball[0]+54.4
    if not 15<depth<38 or abs(ball[1])>29 or me[0]<ball[0]+.5 or dist(me,ball)>25:
        return
    vel=metres(s['theirs_direction'][carrier])
    if not any(r['state']['mode']=='normal' and r['state']['score']==s['score'] and
               r['state']['possession']==[1,carrier] for r in rows[max(0,t-3):t]):
        return
    inside=depth<=28 and abs(ball[1])<=20
    horizon=next((dt for dt in (3,6,9,12) if 0<depth+dt*vel[0]<=28 and abs(ball[1]+dt*vel[1])<=20),None)
    if horizon is None or (not inside and dist(ball,ahead(ball,vel,horizon))<1):
        return
    if inside:
        previous=[r['state'] for r in rows[max(0,t-6):t]]
        if all(z['possession'][0]==1 and metres(z['ball'])[0]+54.4<=28 and abs(metres(z['ball'])[1])<=20 for z in previous):
            return
    return dict(actor=actor,carrier=carrier,early=not inside,depth=round(depth,1),gap=round(dist(me,ball),1))


def starts(rows):
    armed=True
    own=0
    for t,r in enumerate(rows):
        s=r['state']
        if s['score'][1]:
            return
        if s['mode']!='normal' or (t and s['score']!=rows[t-1]['state']['score']):
            armed=True
            own=0
            continue
        own=own+1 if s['possession'][0]==0 else 0
        if own>=5:
            armed=True
        if armed and (cue:=approaching(rows,t)):
            armed=False
            yield t,cue


def menu(game,t,cue,original):
    if original not in LABELS:
        return
    rows=game['decisions']
    s=rows[t]['state']
    fs=game['features']
    actor,carrier=cue['actor'],cue['carrier']
    ball=metres(s['theirs'][carrier])
    me=metres(s['ours'][actor])
    motion=fs['defend_wide_delivery']['approach_model']
    touch=projected(s,'theirs',carrier,6)
    # Behind the play, aim for the route to goal. Reaching the carrier's old position can leave it open.
    guard=ahead(touch,unit(-54.4-touch[0],-touch[1]),4.)
    physical={k:ahead(me,displacement(s,k,6,motion),1) for k in UNIT}
    current=held_key(s)
    if current in UNIT and 'sprint' not in s['sticky']:
        physical['r']=ahead(me,displacement(s,'r',6,motion),1)
    def best(target):
        return min(physical,key=lambda k:dist(physical[k],target))
    intercept=best(touch)
    recover=best(guard)
    actions={original,intercept,recover}
    # Identify an inside passing option and the nearby point that blocks the pass, if one is open.
    support=[]
    outfielders=[projected(s,'ours',j,5) for j,on in enumerate(s['ours_active']) if j and on]
    for j,on in enumerate(s['theirs_active']):
        if not on or j in (0,carrier):
            continue
        p=projected(s,'theirs',j,5)
        if p[0]>=touch[0] or abs(p[1])>18 or not 4<dist(p,touch)<23:
            continue
        room=min(dist(p,q) for q in outfielders)
        if room>=3:
            support.append((dist(p,(-54.4,0))-.4*min(room,10),j,p))
    runner=None
    if support:
        _,runner,p=min(support)
        lane=ahead(p,unit(touch[0]-p[0],touch[1]-p[1]),3)
        actions.add(best(lane))
    cfg=fs['reachable_handoff']
    x,mask=encode(s,rows[max(0,t-12):t])
    probabilities_=probabilities(x,mask,weights(cfg['path'],cfg['sha256']))
    shirt=int(probabilities_.argmax())
    confidence=float(probabilities_[shirt])
    cover=projected(s,'ours',shirt,5)
    if (shirt not in (0,actor) and confidence>=.7 and dist(cover,guard)+2<dist(me,guard)
            and not any(r.get('reply')=='w' for r in rows[max(0,t-6):t])):
        actions.add('w')
    if len(actions)<2:
        return
    options=sorted(actions)
    if (t+actor)%2:
        options.reverse()
    vx,vy=metres(s['theirs_direction'][carrier])
    intro=(f"Our goal left. Their #{carrier} carries {cue['depth']:.0f} m from our goal line, "
           f"{ball[1]:+.0f} m laterally, moving ({vx:+.1f},{vy:+.1f}) m/tick. "
           f"@ #{actor} is chasing from {cue['gap']:.0f} m away, "
           f"aimed {LABELS.get(current,'none').replace('_',' ')}, sprint {'on' if 'sprint' in s['sticky'] else 'off'}. ")
    plain=intro+' | '.join(f'{k}={LABELS[k].replace("_"," ")}' for k in options)
    help_text=(f'Inside runner #{runner} is free. ' if runner is not None else '')
    def describe(k):
        name=LABELS[k].replace('_',' ')
        if k=='w':
            return (f'w=switch, likely #{shirt} ({confidence:.0%}), '
                    f'{dist(cover,guard):.0f} m from the inside blocking point at current speed')
        end=physical.get(k)
        if end is None:
            delta=displacement(s,k,6,motion)
            end=ahead(me,delta,1) if delta is not None else None
        facts='' if end is None else f', {dist(end,touch):.0f} m from carrier, {dist(end,guard):.0f} m from inside block'
        if runner is not None and end is not None:
            facts+=f', {dist(end,lane):.0f} m from pass lane'
        return f'{k}={name}'+facts
    detailed=intro+help_text+'In 0.6 s if held. '+' | '.join(describe(k) for k in options)
    return plain,detailed,dict(original=original,options=options,forecast_switch=shirt,
        switch_probability=round(confidence,4),runner=runner,intercept=intercept,recover=recover,**cue)


def used_in_attack(rows,t):
    own=0
    for i in range(t-1,-1,-1):
        z=rows[i]['state']
        if z['mode']!='normal' or z['score']!=rows[t]['state']['score']:
            return False
        if rows[i].get('central_carry_alert'):
            return True
        own=own+1 if z['possession'][0]==0 else 0
        if own==5:
            return False
    return False


def observation(cfg,options):
    from outlet_pass_intent import pair
    plain,detailed,_=options
    text=plain if cfg['wording']=='plain' else detailed
    if cfg.get('advice'):
        text=cfg['advice']+'\n\n'+text
    return pair(cfg['system'],text)


def reconsider(game,t,original,choose):
    rows=game['decisions']
    cue=approaching(rows,t)
    if cue is None or used_in_attack(rows,t):
        return original
    rows[t]['central_carry_alert']=True
    item=menu(game,t,cue,original)
    if item is None:
        return original
    rows[t]['central_carry_cover']=item[2]
    return choose(observation(game['features']['central_carry_cover'],item))


def messages(game,t):
    rows=game['decisions']
    tag=rows[t]['central_carry_cover']
    assert rows[t]['central_carry_alert'] and not used_in_attack(rows,t)
    item=menu(game,t,approaching(rows,t),tag['original'])
    assert item[2]==tag
    return observation(game['features']['central_carry_cover'],item)
