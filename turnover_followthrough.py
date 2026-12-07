"""Reassess a turnover after four ticks of observed play by the original opposing carrier."""
from math import dist

from first_defender_at_loss import current_menu, turnover
from hard_defense_rl import LABELS
from shot_preparation import metres

AGE=4


def menu(rows,t,original):
    if t<AGE:
        return
    first=rows[t-AGE]
    tag=first.get('first_defender_at_loss')
    if not tag or original not in LABELS:
        return
    s=rows[t]['state']
    carrier=tag['carrier']
    n=s['active']
    if not n or s['possession']!=[1,carrier] or s['score'][1]:
        return
    if any(r['state']['score']!=s['score'] or r['state']['mode']!='normal' or
           r['state']['possession'] not in ([1,carrier],[-1,-1]) for r in rows[t-AGE:t+1]):
        return
    rival=metres(s['theirs'][carrier])
    defender=metres(s['ours'][n])
    gap=dist(rival,defender)
    others=[(dist(metres(p),rival),j) for j,(p,on) in enumerate(zip(s['ours'],s['ours_active'])) if j and j!=n and on]
    if gap>8 or not others:
        return
    helper_gap,helper=min(others)
    start=first['state']
    before=metres(start['ours'][n])
    old_carrier=metres(start['theirs'][carrier])
    info=turnover(rows,t-AGE)
    assert info and info['carrier']==carrier and info['active']==tag['actor']
    info.update(active=n,depth=rival[0]+54.4,width=abs(rival[1]),gap=gap,
                helper=helper,helper_gap=helper_gap,same_shirt=info['shirt_lost']==n)
    pair=current_menu(s,info,original)
    if not pair:
        return
    plain,_,now=pair
    def relation(delta):
        if abs(delta)<.35:
            return 'level'
        return f"{abs(delta):.1f} m {'goal-side' if delta<0 else 'behind'}"
    first_key=first['reply']
    line=(f"0.4 s ago our #{tag['actor']} used {LABELS[first_key].replace('_',' ')}. Their #{carrier} still "
          f"has the ball. @ now controls #{n}. For this shirt the gap went from {dist(before,old_carrier):.1f} "
          f"to {gap:.1f} m, and its position went from {relation(before[0]-old_carrier[0])} "
          f"to {relation(defender[0]-rival[0])} relative to the carrier. ")
    return plain,line+plain,dict(**now,first_tick=t-AGE,first_actor=tag['actor'],first_button=first_key)
