"""Offer a goal-side covering run before the unopposed carrier enters range."""
from math import dist

from close_an_unopposed_central_run import opening as warning
from cover_the_open_side_of_the_keeper import closest_point
from outlet_pass_intent import pair
from passing_targets import held_key
from phase_controls import keys_for
from reassess_speed_after_braking import reconsider as speed
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import UNIT,projected
from shot_preparation import M,metres
from tactical_context import direction


GUIDE=("You control @ and defend the left goal. Their carrier has a clear central run. Consider getting "
       "between his next touch and the goal while another defender closes. Keep your usual movement if it "
       "already protects the lane or offers a better challenge. Your teammates keep moving. Choose one "
       "listed input."+BALANCED_SUFFIX)


def offer(s,usual):
    if usual not in (*UNIT,"5","r","R","x"):
        return
    runner=s["possession"][1]
    point=projected(s,"theirs",runner,6)
    goal=(-M,0)
    remaining=dist(point,goal)
    if remaining<8:
        return
    dx,dy=((b-a)/remaining for a,b in zip(point,goal))
    def between(distance):
        return point[0]+dx*distance,point[1]+dy*distance
    n=s["active"]
    here=metres(s["ours"][n])
    start,end=between(3),between(8)
    target=closest_point(here,start,end)
    me_later=projected(s,"ours",n,6)
    drift=dist(me_later,closest_point(me_later,start,end))
    key=direction(target,here)
    if drift<=2 or dist(here,target)<=1 or key in ("5",usual,held_key(s)):
        return
    names=keys_for(True,True,True)
    teammates=[(dist(projected(s,"ours",j,6),point),j) for j,on in enumerate(s["ours_active"]) if on and j not in (0,n)]
    gap,other=min(teammates)
    text=(f'Their #{runner} is {M+point[0]:.1f} m from our goal line at the projected position in 0.6 s. '
          f'Our #{other} is on course to be {gap:.1f} m from him. @ #{n} is {dist(here,target):.1f} m from '
          f'the goal-side shooting lane. On current motion @ will miss that lane by {drift:.1f} m. '
          f'{usual}=continue {names[usual].replace("_"," ")} | {key}=move {names[key].replace("_"," ")} to cover the lane')
    return dict(menu=text,heading=key,other=other,drift=drift)


def reconsider(game,t,usual,choose):
    k=speed(game,t,usual,choose)
    if not t:
        return k
    rows=game["decisions"]
    s=rows[t]["state"]
    if not warning(game.setdefault("screen_run_memory",{}),t,rows[t-1]["state"],s,k):
        return k
    e=offer(s,k)
    if not e:
        return k
    pick=choose(pair(GUIDE,e["menu"]))
    if pick not in (k,e["heading"]):
        raise ValueError("Unlisted covering input")
    game.setdefault("early_screen_choices",[]).append(dict(tick=t,original=k,key=pick))
    return pick
