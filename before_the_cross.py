"""Identify a wide ball carrier who has a central outlet before the ball leaves their foot."""
from math import dist

from shot_preparation import metres


def situation(state):
    side, carrier = state['possession']
    actor = state['active']
    if side != 1 or not carrier or not actor or state['mode'] != 'normal' or state['score'][1]:
        return
    ball = metres(state['ball'])
    if not -52 < ball[0] < -17 or abs(ball[1]) < 10:
        return
    defenders = {j:metres(p) for j,p in enumerate(state['ours']) if j and state['ours_active'][j]}
    if len(defenders) < 2:
        return
    line = min(ball[0],sorted(metres(p)[0] for j,p in enumerate(state['ours']) if state['ours_active'][j])[1])
    runners = []
    for j, p in enumerate(state['theirs']):
        if j == carrier or not j or not state['theirs_active'][j]:
            continue
        r = metres(p)
        length = dist(r, ball)
        if line-.08 <= r[0] <= -25 and abs(r[1]) < min(17, abs(ball[1])-4) and 4 < length < 31:
            runners.append((dist(r,(-54.4,0))+.18*length, j))
    if not runners:
        return
    velocity = metres(state['theirs_direction'][carrier])
    next_carrier = (ball[0]+2.4*velocity[0]-1,ball[1]+2.4*velocity[1])
    mate = min((j for j in defenders if j!=actor),key=lambda j:dist(defenders[j],next_carrier))
    own_gap, mate_gap = (dist(defenders[j],ball) for j in (actor,mate))
    if min(own_gap, mate_gap) > 10:
        return
    runner = min(runners)[1]
    receiver = metres(state['theirs'][runner])
    cover = min(dist(pos,receiver) for j,pos in defenders.items() if j != mate)
    return dict(actor=actor,carrier=carrier,runner=runner,mate=mate,own_gap=round(own_gap,2),
        mate_gap=round(mate_gap,2),inside_cover=round(cover,2),width=round(abs(ball[1]),2),
        goal_line_distance=round(ball[0]+54.4,2))
