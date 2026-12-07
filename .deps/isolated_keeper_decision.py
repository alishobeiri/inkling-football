"""Offer a goalkeeper call on a through run only when the outfielders cannot cover the approach."""
from math import dist

from defender_before_keeper import race
from defensive_switch import SWITCH_RULES
from keeper_angle import exposed
from keeper_support import open_square_pass
from phase_controls import KEEPER_RULES, keys_for
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import projected
from shot_preparation import M


SYSTEM=("You control the outfielder @ for one tick. Our goal is to the left. Read whether the keeper "
        "has time to narrow the angle on this breakaway, and whether staying in goal leaves the attacker "
        "a worse shot. You keep playing the outfielder while the keeper reacts. "+KEEPER_RULES+" "+SWITCH_RULES+BALANCED_SUFFIX)


def opportunity(rows,t):
    s=rows[t]["state"]
    if s["score"][1] or not exposed(rows,t) or open_square_pass(s) or race(s):
        return
    n=s["possession"][1]
    players=[j for j,on in enumerate(s["ours_active"]) if j and on]
    nearest=(float("inf"),None)
    for ticks in (0,3,6,10):
        point=projected(s,"theirs",n,ticks)
        gap,j=min((dist(projected(s,"ours",j,ticks),point),j) for j in players)
        if gap<nearest[0]:
            nearest=(gap,j)
    if nearest[0]<=2.5:
        return
    now=projected(s,"theirs",n,0)
    later=projected(s,"theirs",n,4)
    goal=(-M,0.)
    if dist(now,goal)-dist(later,goal)<.35:
        return
    keeper=projected(s,"ours",0,0)
    return dict(carrier=n,keeper_gap=dist(keeper,now),keeper_depth=keeper[0]+M,
                carrier_depth=dist(goal,now),defender=nearest[1],defender_gap=nearest[0])


def offer(state,key,facts,held=False):
    name=keys_for(False,True)[key].replace("_"," ")
    if held:
        return (f'Our keeper is {state["ours"][0][0]*M+M:.1f} m off the goal line. '
                f'{key}=continue {name} with @ and keep the keeper coming | G=release the keeper to recover the goal line')
    return (f'Their #{facts["carrier"]} is running toward goal, {facts["carrier_depth"]:.0f} m out. '
            f'@ is #{state["active"]}. Our nearest projected defender #{facts["defender"]} stays '
            f'{facts["defender_gap"]:.1f} m from the runner on present paths over one second. '
            f'The keeper is {facts["keeper_depth"]:.1f} m off the line and {facts["keeper_gap"]:.1f} m '
            f'from the attacker. {key}=keep {name} with @ and leave the keeper to position normally | '
            'g=call the keeper to narrow the angle now')
