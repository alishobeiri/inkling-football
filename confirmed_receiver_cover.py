"""Show the outfielder where a confirmed opponent receiver has a route past the keeper."""
from math import dist

from delivery_approach import displacement
from hard_defense_rl import LABELS
from lead_reception import ahead, dot, unit
from passing_targets import held_key
from short_pass_projection import UNIT, projected
from shot_preparation import metres


def receipt(rows,t):
    if not t:
        return
    s=rows[t]['state']
    side,shirt=s['possession']
    if side!=1 or shirt<=0 or s['score'][1] or s['mode']!='normal' or not s['active']:
        return
    ball=metres(s['ball'])
    if not 1<ball[0]+54.4<=34 or abs(ball[1])>18 or s['ball'][2]>1.5:
        return
    for i in range(t-1,max(-1,t-36),-1):
        old=rows[i]['state']
        if old['mode']!='normal' or old['score']!=s['score'] or old['possession'][0]==0:
            return
        if old['possession'][0]==1:
            previous=old['possession'][1]
            if previous==shirt or dist(ball,metres(old['ball']))<3:
                return
            return dict(passer=previous,receiver=shirt,actor=s['active'],last_passer_tick=i)


def clearance(start,end,player):
    line=(end[0]-start[0],end[1]-start[1])
    fraction=max(0,min(1,dot((player[0]-start[0],player[1]-start[1]),line)/max(.01,dot(line,line))))
    return dist(player,ahead(start,line,fraction))


def lanes(s,info):
    carrier=projected(s,'theirs',info['receiver'],3)
    keeper=projected(s,'ours',0,3)
    others=[projected(s,'ours',j,3) for j,on in enumerate(s['ours_active']) if on and j not in (0,s['active'])]
    result={}
    for sign in (-1,1):
        goal=(-54.4,2.7*sign)
        k=clearance(carrier,goal,keeper)
        field=min((clearance(carrier,goal,p) for p in others),default=99.)
        result[sign]=(k,field)
    return carrier,result


def menu(game,t,info,usual):
    s=game['decisions'][t]['state']
    if usual not in LABELS:
        return
    carrier,routes=lanes(s,info)
    me=metres(s['ours'][s['active']])
    gap=dist(carrier,me)
    if gap>22:
        return
    motion=game['features']['defend_wide_delivery']['approach_model']
    keys=list(UNIT)
    if held_key(s) in UNIT:
        keys.append('R' if 'sprint' in s['sticky'] else 'r')
    ends={k:ahead(me,displacement(s,k,6,motion),1) for k in keys}
    def screen(y):
        goal=(-54.4,y)
        axis=unit(goal[0]-carrier[0],goal[1]-carrier[1])
        reach=dot((me[0]-carrier[0],me[1]-carrier[1]),axis)
        depth=min(max(1.8,reach),8.,.75*dist(carrier,goal))
        return ahead(carrier,axis,depth)
    points={i:screen(2.7*i) for i in (-1,0,1)}
    def best(point):
        return min(ends,key=lambda k:dist(ends[k],point))
    actions=sorted({usual,best(carrier),*(best(p) for p in points.values())})
    if len(actions)<2:
        return
    base=(f'Our goal left. Their #{info["passer"]} passed to #{info["receiver"]}, who now has the ball '
          f'{54.4+carrier[0]:.0f} m from our goal line. @ #{info["actor"]} is {gap:.1f} m from his next touch. ')
    simple=base+' | '.join(f"{k}={LABELS[k].replace('_',' ')}" for k in actions)
    upper,lower=routes[-1],routes[1]
    geometry=(f'From his projected touch, straight shots to the upper / lower part of our goal pass '
              f'{upper[0]:.1f} / {lower[0]:.1f} m from our keeper and {upper[1]:.1f} / {lower[1]:.1f} m '
              'from the closest other outfielder. Smaller means more cover. '
              'For each held direction: estimated metres in 0.6 s to carrier / upper block / lower block. ')
    labels=[]
    for k in actions:
        label=LABELS[k].replace('_',' ')
        d=displacement(s,k,6,motion)
        if d is not None:
            end=ahead(me,d,1)
            label+=f', {dist(end,carrier):.1f} / {dist(end,points[-1]):.1f} / {dist(end,points[1]):.1f}'
        labels.append(k+'='+label)
    return simple,base+geometry+' | '.join(labels),dict(**info,options=actions,original=usual,
        upper_min=round(min(upper),2),lower_min=round(min(lower),2))
