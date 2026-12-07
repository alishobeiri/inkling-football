"""Estimate which off-ball opponent could receive without close goal-side cover."""
from math import dist, exp, log

from first_touch_danger import log_odds
from lead_reception import dot, unit
from opponent_receiver import encode, probabilities, weights
from short_pass_projection import projected
from shot_preparation import metres
from tactical_context import lane_gap

HORIZON = 28


def candidates(s,prior):
    side,passer=s['possession']
    if s['mode']!='normal' or s['score'][1] or side!=1 or passer<=0 or not s['active']:
        return []
    ball=metres(s['theirs'][passer])
    if not -51<ball[0]<8:
        return []
    intended=[]
    for j,on in enumerate(s['theirs_active']):
        if not on or j in (0,passer):
            continue
        spot=projected(s,'theirs',j,5)
        if 0<54.4+spot[0]<45 and abs(spot[1])<26 and dist(ball,spot)<49:
            intended.append((j,spot))
    if not intended:
        return []
    xs,mask=encode(s)
    odds=probabilities(xs,mask,weights(prior['path'],prior['sha256']))
    backs=[(k,projected(s,'ours',k,5)) for k,on in enumerate(s['ours_active']) if k and on]
    line=sorted(metres(p)[0] for p,on in zip(s['ours'],s['ours_active']) if on)
    if not backs or len(line)<2:
        return []
    pvel=metres(s['theirs_direction'][passer])
    result=[]
    for j,spot in intended:
        axis=unit(-54.4-spot[0],-spot[1])
        cover=sorted((dist(v,spot),k) for k,v in backs if dot((v[0]-spot[0],v[1]-spot[1]),axis)>0)
        near=sorted((dist(v,spot),k) for k,v in backs)
        rx,ry=metres(s['theirs_direction'][j])
        ar=unit(spot[0]-ball[0],spot[1]-ball[1])
        probability=float(odds[j])
        to_cover=cover[0][0] if cover else 35.
        x=[log(max(1e-8,probability)),54.4+spot[0],abs(spot[1]),54.4+ball[0],abs(ball[1]),
           dist(ball,spot),ball[0]-spot[0],-rx,-ry*(1 if spot[1]>=0 else -1),
           dot(pvel,ar),near[0][0],min(35,to_cover),float(not cover),float(near[0][1]==s['active']),
           54.4*lane_gap(tuple(v/54.4 for v in ball),tuple(v/54.4 for v in spot),
                         [(v[0]/54.4,v[1]/54.4) for _,v in backs]),
           float(spot[0]<min(0,ball[0],line[1]))]
        result.append(dict(shirt=j,spot=spot,x=x,base=probability,cover=near[0][1],
                           cover_gap=near[0][0],goal_side_gap=to_cover))
    return result


def risk(candidate,model):
    return 1/(1+exp(-max(-30,min(30,log_odds(candidate['x'],model)))))


def actual(rows,tick):
    s=rows[tick]['state']
    passer=s['possession'][1]
    for age,r in enumerate(rows[tick+1:tick+HORIZON+1],1):
        z=r['state']
        if z['score']!=s['score'] or z['mode']!='normal' or z['possession'][0]==0:
            break
        side,n=z['possession']
        if side!=1 or n==passer:
            continue
        b=metres(z['theirs'][n])
        axis=unit(-54.4-b[0],-b[1])
        defended=any(dist(b,q)<=4 and dot((q[0]-b[0],q[1]-b[1]),axis)>=0
                     for j,(p,on) in enumerate(zip(z['ours'],z['ours_active'])) if j and on
                     for q in [metres(p)])
        exposed=n>0 and 0<54.4+b[0]<=34 and abs(b[1])<=18 and not defended
        return n,age,exposed
    return -1,0,False


def warning(s,cfg):
    options=candidates(s,cfg['prior'])
    if options:
        chance,c=max(((risk(c,cfg['head']),c) for c in options),key=lambda v:v[0])
        if chance>=cfg['threshold']:
            return dict(shirt=c['shirt'],probability=round(chance,4),passer=s['possession'][1],
                        actor=s['active'])


def flight_update(previous,s,alert,cfg):
    from crowded_regain import probability
    from incoming_central_pass import candidates as in_flight
    if previous['possession']!=[1,alert['passer']] or previous['score']!=s['score']:
        return
    options=in_flight(previous,s)
    if options:
        p,c=max(((probability(e['x'],cfg['weights']),e) for e in options),key=lambda e:e[0])
        if p>=cfg['cut'] and c['shirt']==alert['shirt'] and c['t']>=2:
            return dict(alert,actor=s['active'],receipt_probability=round(p,4),eta=c['t'],meet=c['meet'])


def menu(game,t,original,alert,age):
    from delivery_approach import displacement
    from hard_defense_rl import LABELS
    from lead_reception import ahead
    from passing_targets import held_key
    from player_context import ROLES
    from short_pass_projection import UNIT

    s=game['decisions'][t]['state']
    n,passer,runner=alert['actor'],alert['passer'],alert['shirt']
    flight='meet' in alert
    if (original not in LABELS or not n or s['active']!=n or s['mode']!='normal' or s['score'][1] or
            (s['possession'][0]!=-1 if flight else s['possession']!=[1,passer]) or not s['theirs_active'][runner]):
        return
    me=metres(s['ours'][n])
    target=alert['meet'] if flight else projected(s,'theirs',runner,6)
    touch=metres(s['ball']) if flight else projected(s,'theirs',passer,6)
    if dist(me,target)>24 or dist(target,touch)<2:
        return
    lane=ahead(target,unit(touch[0]-target[0],touch[1]-target[1]),3.)
    guard=ahead(target,unit(-54.4-target[0],-target[1]),2.5)
    motion=game['features']['defend_wide_delivery']['approach_model']
    directions=list(UNIT)
    if held_key(s) in UNIT:
        directions.append('R' if 'sprint' in s['sticky'] else 'r')
    ends={k:ahead(me,displacement(s,k,6,motion),1) for k in directions}
    actions={original}
    for point in (touch,lane,guard):
        actions.add(min(ends,key=lambda k:dist(ends[k],point)))
    if len(actions)<2:
        return
    others=[(k,projected(s,'ours',k,6)) for k,on in enumerate(s['ours_active']) if k and k!=n and on]
    if not others:
        return
    helper,backup=min(others,key=lambda item:dist(item[1],guard))
    other_carrier=min(dist(p,touch) for _,p in others)
    role=ROLES[s['ours_roles'][n]]
    phase=(f"The ball has left their #{passer}. Its flight points to #{runner} in about {alert['eta']/10:.1f} s "
           f"({alert['receipt_probability']:.0%} estimated chance he receives). " if flight else
           f"Their #{passer} still has the ball. There is a {alert['probability']:.0%} estimated chance "
           f"that #{runner} receives centrally without close goal-side cover within 2.8 s. ")
    focus='ball' if flight else 'projected carrier'
    header=(phase+
            f"@ #{n} ({role}) is {dist(me,touch):.0f} m from the {focus} and "
            f"{dist(me,guard):.0f} m from the runner's goal-side shoulder. Our #{helper} projects "
            f"{dist(backup,guard):.0f} m from that shoulder. Closest teammate to the {focus} projects "
            f"{other_carrier:.0f} m away. The shoulder is 2.5 m between the runner and our goal. "
            f"Heading {LABELS.get(held_key(s),'none').replace('_',' ')}, sprint "
            f"{'on' if 'sprint' in s['sticky'] else 'off'}. ")
    if age:
        header+=f"Reassessing {age/10:.1f} s later. "
    header+=f"If held for 0.6 s, distances to {focus} / pass lane / goal-side shoulder in metres. "
    options=sorted(actions)
    lines=[]
    for k in options:
        end=ends.get(k)
        label=LABELS[k].replace('_',' ')
        if end is not None:
            label+=f" {dist(end,touch):.1f} / {dist(end,lane):.1f} / {dist(end,guard):.1f}"
        if k==original:
            label+=' (usual)'
        lines.append(k+'='+label)
    return header+' | '.join(lines),dict(options=options,original=original,**alert,age=age)
