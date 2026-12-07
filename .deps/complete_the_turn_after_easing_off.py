"""Offer the interrupted direction on the first input after a defensive sprint release."""
from math import dist

from outlet_pass_intent import pair
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from reassess_speed_after_braking import reconsider as speed
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import UNIT,projected
from shot_preparation import M,metres


GUIDE=("You defend the left goal. Last tick you used your one button to release sprint before a duel. "
       "Your earlier direction request therefore never reached the game. Look at the runner now and decide "
       "whether to complete that turn or use the new proposed action. A direction moves at controlled "
       "speed. Starting sprint keeps the held heading. Choose one listed input."+BALANCED_SUFFIX)


def menu(before,s,intended,usual):
    n=s["active"]
    heading=held_key(s)
    if (not n or n!=before["active"] or s["mode"]!="normal" or s["score"]!=before["score"] or s["score"][1]
            or s["possession"][0]==0 or usual not in (*UNIT,"5","r") or intended not in UNIT
            or intended in (usual,heading) or heading not in UNIT or "sprint" in s["sticky"]
            or "sprint" not in before["sticky"] or held_key(before)==intended):
        return
    side,shirt=s["possession"]
    if side<0:
        distance,shirt=min((dist(metres(p),metres(s["ball"])),j) for j,p in enumerate(s["theirs"])
                           if j and s["theirs_active"][j])
        if distance>4:
            return
    if not shirt:
        return
    me=metres(s["ours"][n])
    them=metres(s["theirs"][shirt])
    future=projected(s,"theirs",shirt,4)
    depth=dist(future,(-M,0))
    target=tuple(v+min(1,2/max(.01,depth))*(w-v) for v,w in zip(future,(-M,0)))
    def relative(point):
        dx,dy=(x-y for x,y in zip(point,me))
        return f'{abs(dx):.1f} m {"right" if dx>=0 else "left"} and {abs(dy):.1f} m {"down" if dy>=0 else "up"}'
    held=KEY_TO_ACTION[heading].replace("_"," ")
    intended_name=KEY_TO_ACTION[intended].replace("_"," ")
    next_action=f"resume sprint {held}" if usual=="r" else "keep the held direction" if usual=="5" else (
        "steer "+KEY_TO_ACTION[usual].replace("_"," "))
    where=f'Their #{shirt} has the ball' if side==1 else f'The ball is loose near their #{shirt}'
    options=[f'{intended}=complete the previous turn {intended_name}',f'{usual}={next_action}']
    if (s["steps_left"]+n)%2:
        options.reverse()
    return (f'{where}, {dist(them,(-M,0)):.1f} m from goal. @ #{n} is {dist(me,them):.1f} m from him, moving '
            f'{held} with sprint off. In 0.4 s the runner projects to be {relative(future)} from @. A blocking '
            f'point 2 m on the goal side of that touch is {relative(target)} from @. Last tick we deferred '
            f'{intended_name}. '+" | ".join(options))


def reconsider(game,t,usual,choose):
    chosen=speed(game,t,usual,choose)
    if chosen=="R" and chosen!=usual:
        game["interrupted_turn"]=dict(tick=t,intended=usual)
        return chosen
    pending=game.pop("interrupted_turn",None)
    if not pending or pending["tick"]+1!=t or chosen!=usual:
        return chosen
    rows=game["decisions"]
    intended=pending["intended"]
    text=menu(rows[t-1]["state"],rows[t]["state"],intended,chosen)
    if text is None:
        return chosen
    key=choose(pair(GUIDE,text))
    if key not in (chosen,intended):
        raise ValueError("Unlisted turn following sprint release")
    game.setdefault("turn_after_release",[]).append(dict(tick=t,original=chosen,intended=intended,key=key))
    return key
