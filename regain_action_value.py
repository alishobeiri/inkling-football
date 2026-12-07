"""Compare first-touch actions by matched goals and the estimated value of the resulting state."""
from math import exp
from counterattack_exposure import cover,pass_interception,threat
from first_touch_danger import log_odds
from first_touch_kick import cues
from first_touch_lanes import carrying_lanes,offer as lanes
from pass_delivery_value import routes
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT
from shot_preparation import metres

SYSTEM=('You control @ and attack right. On this first touch compare carrying and passing against the actual '
        'goals that followed those buttons in hard-match replays. A pass request can be interrupted before '
        'the ball is kicked. Choose one button.'+MENU_SUFFIX)


def features(rows,t,tag,config):
    s=rows[t]['state'];head=held_key(s);passes=routes(s)
    opponents=[n for n,on in enumerate(s['theirs_active']) if on]
    runs=carrying_lanes(s,opponents)
    origin=cover(s,metres(s['ball']))
    home_risk=threat(origin,config['exposure'])
    risk_from=lambda facts:threat(facts,config['exposure'])
    values={};readiness={}
    for k in tag['options']:
        is_pass=k in ('p','l') and k in passes
        direction=head if k=='5' else k
        run=runs.get(direction)
        kick=0.;route_gain=0.;room=0.;lane_gap=0.;cost=home_risk
        if is_pass:
            kick=1/(1+exp(-log_odds(cues(rows,t,k),config['kick'])))
            readiness[k]=kick
            r=passes[k];route_gain=r['gain'];lane_gap,room=r['features'][10:12]
            cut=risk_from(pass_interception(s,k,r)['facts'])
            cost=[kick*b+(1-kick)*a for a,b in zip(home_risk,cut)]
        carry_gain=run['gain'] if run else 0.
        carry_space=run['room'] if run else 0.
        direction_x=UNIT[direction][0] if direction in UNIT else 0.
        current=k==tag['original']
        values[k]=[float(current),float(is_pass),float(k=='l'),float(k=='p'),float(bool(run)),float(k=='5'),
                   direction_x,carry_gain/4,min(8,carry_space)/4,route_gain/30,min(10,lane_gap)/5,min(20,room)/10,
                   kick,kick*route_gain/30,kick*min(10,lane_gap)/5,float(is_pass)*home_risk[1],
                   float(bool(run))*home_risk[1],float(is_pass)*origin['depth']/54.4,
                   float(bool(run))*origin['depth']/54.4,cost[0]*10,cost[1],
                   int(direction==head and bool(run)),float(is_pass and s['score'][1]==0)]
    return values,readiness


def choice(xs,tag,model,clean):
    original=tag['original'];ws=model['weights'];weight=2 if clean else 1
    best=None;top=model['cut']
    for button,x in xs.items():
        if button==original:continue
        contrast=[(a-b)/c for a,b,c in zip(x,xs[original],model['scale'],strict=True)]
        gf,ga=[sum(a*b for a,b in zip(w,contrast,strict=True)) for w in ws]
        advantage=gf-weight*ga
        if advantage>=top and ga<=model['ga_tolerance']:
            top=advantage;best=(button,gf,ga)
    return best


def offer(rows,t,original,config):
    basic=lanes(rows,t,original,None)
    if not basic:return
    text,tag=basic
    xs,readiness=features(rows,t,tag,config)
    ranked=choice(xs,tag,config['rank'],rows[t]['state']['score'][1]==0)
    if ranked is None:return
    alternative,gf,ga=ranked
    keys=tag['options'];prefix,menu=text.split(keys[0]+'=',1)
    options=[(k,p) for k,p in zip(keys,(keys[0]+'='+menu).split(' | '),strict=True) if k in (original,alternative)]
    labels=[]
    for k,part in options:
        if k in readiness:part+=f", estimated {readiness[k]:.0%} chance of making kicking contact"
        labels.append(part)
    text=prefix+f"Matched goal outcomes favor {KEY_TO_ACTION[alternative].replace('_',' ')}. "+' | '.join(labels)
    return text,dict(original=original,alternative=alternative,options=[k for k,_ in options],
                     gf_advantage=round(gf,5),ga_advantage=round(ga,5))
