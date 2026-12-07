"""Estimate whether a pressed ground-pass button will reach the physical kick."""
from math import dist,hypot
from pass_delivery_value import routes
from passing_targets import held_key
from short_pass_projection import UNIT
from shot_preparation import metres


def cues(rows,t,k):
    s=rows[t]['state'];n=s['active']
    me=metres(s['ours'][n]);ball=metres(s['ball']);v=metres(s['ours_direction'][n])
    gap,rival=min((dist(me,metres(p)),j) for j,(p,on) in enumerate(zip(s['theirs'],s['theirs_active'])) if on)
    dx,dy=(q-p for p,q in zip(me,metres(s['theirs'][rival])))
    rv=metres(s['theirs_direction'][rival])
    aim=UNIT[held_key(s)];route=routes(s)[k]
    history=rows[max(0,t-10):t]
    active_age=0
    for r in reversed(history):
        if r['state']['active']!=n:break
        active_age+=1
    last=next((j+1 for j,r in enumerate(reversed(history)) if r['state']['possession'][0]==1),11)
    slide=next((j+1 for j,r in enumerate(reversed(history)) if r['state']['active']==n and r.get('reply')=='t'),11)
    motion=hypot(*v)
    return [int(k=='l'),gap,dist(me,ball),s['ball'][2],hypot(*metres(s['ball_direction'])),s['ball_direction'][2],
            motion,(v[0]*aim[0]+v[1]*aim[1])/max(.05,motion),((v[0]-rv[0])*dx+(v[1]-rv[1])*dy)/max(.05,gap),
            ((ball[0]-me[0])*dx+(ball[1]-me[1])*dy)/max(.05,gap),active_age,last,slide,
            'sprint' in s['sticky'],'dribble' in s['sticky'],me[0],abs(me[1]),route['gain'],*route['features'][10:12]]
