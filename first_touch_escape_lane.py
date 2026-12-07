"""Compare the ordinary forward run with turning into space at a threatened first touch."""
from math import dist

from first_touch_lanes import carrying_lanes
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT
from shot_preparation import metres


SYSTEM = ('You control @ and attack right. A defender can challenge immediately after this touch. '
          'Keep the ball moving. Compare the room on the forward run with turning away and keeping '
          'your body between the opponent and the ball. Choose the run that helps us win without conceding.'
          + MENU_SUFFIX)


def offer(rows,index,original):
    s=rows[index]['state'];n=s['active']
    if index==0 or n<=0 or s['mode']!='normal' or s['score'][1] or s['ball'][0]>=0 or s['possession']!=[0,n]:
        return
    forward=held_key(s) if original=='5' else original
    if forward not in ('6','9','3'):
        return
    previous=rows[index-1];before=previous['state']
    if before['mode']!='normal' or before['score']!=s['score']:
        return
    age=0
    if before['possession']==[0,n]:
        last=previous.get('first_touch_escape_lane')
        if not last or previous.get('reply')!=last['turn'] or last['age']>=2:
            return
        age=last['age']+1
    else:
        # Ignore loose-ball frames inside the same player's continuing possession.
        owner=next((r['state']['possession'] for r in reversed(rows[max(0,index-20):index])
                    if r['state']['possession'][0]!=-1),None)
        if owner==[0,n]:
            return
    opponents=[j for j,on in enumerate(s['theirs_active']) if on]
    here=metres(s['ours'][n])
    gap,rival=min((dist(here,metres(s['theirs'][j])),j) for j in opponents)
    if gap>4.5:return
    runs=carrying_lanes(s,opponents);plan=runs.get(forward)
    if plan is None or plan['room']>2.25:return
    turns=[k for k in ('2','8','1','7') if k in runs and
           (k in ('2','8') or here[0]>-42)]
    if not turns:return
    turn=max(turns,key=lambda k:(runs[k]['room'],UNIT[k][0]))
    if runs[turn]['room']<plan['room']+.75:return
    keys=[original,turn]
    if (index+n)%2:keys.reverse()
    labels={}
    for k,direction in ((original,forward),(turn,turn)):
        labels[k]=(f"{KEY_TO_ACTION[direction].replace('_',' ')}, nearest rival on projected run "
                   f"{runs[direction]['room']:.1f} m, {runs[direction]['gain']:+.1f} m upfield")
    text=(f"Minute {index*90//3000}, {s['score'][0]}-{s['score'][1]}. @ #{n} has the ball "
          f"{54.4+here[0]:.0f} m from our goal. Their #{rival} is {gap:.1f} m away. "
          +' | '.join(k+'='+labels[k] for k in keys))
    return text,dict(original=original,options=keys,turn=turn,age=age,actor=n,rival=rival)
