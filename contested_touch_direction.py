"""Compare available movements before the controlled outfielder reaches a contested ball."""
from math import dist,hypot

from lead_reception import ahead,dot,unit
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT
from shot_preparation import metres


SYSTEM=('You control @. Our goal is left. The ball is still contested in our half. Choose the '
        'button that gives us controlled possession and keeps the opponent away from goal. The estimates '
        'come from replaying each movement and letting our team react for two seconds.'+MENU_SUFFIX)


def observe(s,original):
    n=s['active'];side=s['possession'][0]
    if (original not in KEY_TO_ACTION or n<=0 or side==0 or s['score'][1] or s['mode']!='normal'
            or not -.98<s['ball'][0]<0 or s['ball'][2]>1.25):
        return
    me=metres(s['ours'][n]);v=metres(s['ours_direction'][n])
    ball=metres(s['ball']);bv=metres(s['ball_direction']);gap=dist(me,ball)
    if gap>5.8:return
    eta=min((1,2,3),key=lambda t:dist(ahead(me,v,t),ahead(ball,bv,t)))
    meet=ahead(ball,bv,eta);miss=dist(ahead(me,v,eta),meet)
    if miss>2.4 or (gap>2.5 and gap-miss<.35):return
    rivals=[(dist(ahead(metres(p),metres(s['theirs_direction'][j]),eta),meet),j)
            for j,p in enumerate(s['theirs']) if s['theirs_active'][j]]
    room,rival=min(rivals)
    if room>4:return
    enemy=ahead(metres(s['theirs'][rival]),metres(s['theirs_direction'][rival]),eta)
    return dict(actor=n,side=side,rival=rival,gap=gap,miss=miss,room=room,eta=eta,me=me,v=v,meet=meet,
                away=unit(meet[0]-enemy[0],meet[1]-enemy[1]),toward=unit(meet[0]-me[0],meet[1]-me[1]),
                home=unit(-54.4-meet[0],-meet[1]),enemy=enemy,ball_speed=hypot(*bv),head=held_key(s),
                sprint='sprint' in s['sticky'],original=original,goals=s['score'][0])


def vector(f,k):
    h=f['head'] if k=='5' else k
    directional=h in UNIT
    u=UNIT.get(h,(0,0))
    speed=hypot(*f['v']);stride=max(.35,min(.85,speed+.18))
    moved=ahead(f['me'],(.5*f['v'][0]+.5*u[0]*stride,.5*f['v'][1]+.5*u[1]*stride),f['eta'])
    target=ahead(f['meet'],u,1.4)
    geometry=[1.,dot(u,f['toward']),dot(u,f['away']),dot(u,unit(*f['v'])),dot(u,f['home']),
              min(4,dist(moved,f['meet']))/3,min(6,dist(target,f['enemy']))/4,u[0],
              float(directional and f['head']==h),float(k==f['original']),float(not directional)]
    state=[1.,int(f['side']==1),f['gap']/5,f['miss']/2.4,f['room']/4,(f['eta']-1)/2,
           min(1,speed),min(2,f['ball_speed'])/2,(54.4+f['me'][0])/54.4,abs(f['me'][1])/34,int(f['sprint'])]
    return [a*b for a in geometry for b in state]


def prediction(x,model):
    scaled=[max(-4,min(4,(n-m)/s)) for n,m,s in zip(x,model['mean'],model['scale'],strict=True)]
    return [max(0.,min(1.,b+sum(q*w for q,w in zip(scaled,ws,strict=True)))) for b,ws in zip(model['bias'],model['weights'],strict=True)]


def offer(rows,t,original,config):
    f=observe(rows[t]['state'],original)
    if f is None:return
    if any('contested_touch_direction' in r for r in rows[max(0,t-60):t]):return
    estimates={k:prediction(vector(f,k),config['model']) for k in dict.fromkeys((original,*UNIT))}
    def value(k):
        secure,exposed=estimates[k]
        return secure-exposed
    best=max(estimates,key=value)
    if best==original or value(best)-value(original)<config['margin']:return
    keys=[original,best] if (t+f['actor'])%2 else [best,original]
    text=(f"@ #{f['actor']} is {f['gap']:.1f} m from the ball, {54.4+f['me'][0]:.0f} m from our goal. "
          f"Their #{f['rival']} is projected {f['room']:.1f} m from the challenge in {f['eta']/10:.1f} seconds. ")
    labels=[]
    for k in keys:
        secure,exposed=estimates[k]
        labels.append(f"{k}={KEY_TO_ACTION[k].replace('_',' ')}, our control {secure:.0%}, opponent control in our half {exposed:.0%}")
    return text+' | '.join(labels),dict(original=original,options=keys,recommended=best,actor=f['actor'],rival=f['rival'])
