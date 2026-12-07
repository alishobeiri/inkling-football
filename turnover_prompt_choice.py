"""Describe the shared match state where two defensive prompt configurations first disagree."""
from math import dist

from delivery_approach import displacement
from lead_reception import ahead, unit
from short_pass_projection import projected
from shot_preparation import metres


def conditions(s,tag,alternative,model):
    old=tag['original']
    n=s['active']
    carrier=tag['carrier']
    me=metres(s['ours'][n])
    rival=metres(s['theirs'][carrier])
    touch=projected(s,'theirs',carrier,6)
    goal=(-54.4,0)
    block=ahead(touch,unit(goal[0]-touch[0],-touch[1]),min(3.8,.6*dist(goal,touch)))
    changes=[]
    for k in (old,alternative):
        move=displacement(s,k,6,model)
        if move is None:
            break
        end=ahead(me,move,1)
        changes.append((dist(end,touch),dist(end,block)))
    comparable=len(changes)==2
    dc=changes[1][0]-changes[0][0] if comparable else 0
    db=changes[1][1]-changes[0][1] if comparable else 0
    mates=[dist(metres(p),rival) for j,(p,on) in enumerate(zip(s['ours'],s['ours_active'])) if on and j not in (0,n)]
    gap=dist(me,rival)
    return dict(already_behind=me[0]>rival[0]+.5,within_one_and_half_metres=gap<1.5,
        carrier_inside_twenty_metres=rival[0]+54.4<20,another_defender_nearer=min(mates)+1<gap,
        protecting_a_lead=s['score'][0]>s['score'][1],turnover_choice_covers=alternative==tag['cover'],
        turnover_choice_closes=alternative==tag['press'],turnover_choice_tackles=alternative=='t',
        new_route_farther_from_both=comparable and dc>.3 and db>.3,
        new_route_farther_from_carrier=comparable and dc>.75,
        new_route_closer_to_block=comparable and db<-.75)
