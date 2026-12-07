"""Estimate whether an own-half pass request has already put the ball carrier into a kicking motion."""
from math import dist, exp, hypot

from first_touch_danger import log_odds
from passing_targets import held_key
from short_pass_projection import UNIT
from shot_preparation import metres

KICKS=('p','l','h','s')


def motion_inputs(rows,t):
    s=rows[t]['state']
    n=s['active']
    if not n or s['possession']!=[0,n] or s['ball'][0]>=0 or s['mode']!='normal':
        return
    history=[]
    requests=[]
    for j in range(t-1,max(-1,t-17),-1):
        r=rows[j]
        old=r['state']
        if (old['active']!=n or old['mode']!='normal' or old['score']!=s['score']
                or old['possession'] not in ([0,n],[-1,-1])):
            break
        history.append(old)
        if r['reply'] in KICKS:
            requests.append((t-j,r['reply']))
    if not requests:
        return
    age,key=requests[0]
    ball=metres(s['ball'])
    me=metres(s['ours'][n])
    vx,vy=metres(s['ours_direction'][n])
    dx,dy=ball[0]-me[0],ball[1]-me[1]
    speed=max(.05,hypot(vx,vy))
    along=(dx*vx+dy*vy)/speed
    cross=abs(dx*vy-dy*vx)/speed
    head=held_key(s)
    ux,uy=UNIT.get(head,(0,0))
    x=[age, min(age,5), requests[-1][0],len(requests),len(history),
       *[key==k for k in KICKS],len({k for _,k in requests})>1,dx,dy*(1 if ball[1]>0 else -1),
       along,cross,dist(ball,me),s['ball'][2],hypot(*metres(s['ball_direction'])),s['ball_direction'][2],
       speed, vx*ux+vy*uy, 'sprint' in s['sticky'],'dribble' in s['sticky'],
       min(dist(me,metres(p)) for p,on in zip(s['theirs'],s['theirs_active']) if on)]
    for lag in (1,3):
        z=history[min(lag,len(history))-1]
        v=metres(z['ours_direction'][n])
        x.extend([speed-hypot(*v),dist(ball,me)-dist(metres(z['ball']),metres(z['ours'][n])),
                  int(z['possession'][0]<0),int(held_key(z)!=head)])
    return x


def probability(x, model):
    return 1/(1+exp(-max(-30,min(30,log_odds(x,model)))))
