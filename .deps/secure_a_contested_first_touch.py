"""Let Inkling ease off sprint the first tick the simulator credits it with a contested ball."""
from math import dist

from outlet_pass_intent import pair
from passing_targets import held_key
from phase_controls import keys_for
from player_context import KEY_TO_ACTION
from reassess_speed_after_braking import reconsider as speed
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import projected
from shot_preparation import M,metres


GUIDE=("You defend left. Our outfielder @ has just been credited with the ball in a challenge. "
       "The opponent may win the next touch before any pass is kicked. Decide whether to keep the intended "
       "input or ease off sprint for a more controlled touch. Releasing sprint uses this tick's button and "
       "keeps the held direction. Choose one listed input."+BALANCED_SUFFIX)


def opening(memory,t,before,s,usual):
    n=s["active"]
    if (not n or s["mode"]!="normal" or s["score"][1] or before["mode"]!="normal" or
        before["score"]!=s["score"] or s["possession"]!=[0,n] or before["possession"]==[0,n] or
        s["ball"][0]>=0 or "sprint" not in s["sticky"] or t<memory.get("next",0)):
        return
    rivals=[j for j,on in enumerate(s["theirs_active"]) if on]
    if not rivals:
        return
    here=metres(s["ours"][n])
    near,rival=min((dist(here,metres(s["theirs"][j])),j) for j in rivals)
    if near>2:
        return
    memory["next"]=t+50
    text=None
    h=held_key(s)
    buttons=keys_for(True,True,True)
    if usual!="R" and usual in KEY_TO_ACTION:
        name=buttons[usual].replace("_"," ")
        if usual=="r":
            name="continue sprint on the held direction"
        heading=buttons[h].replace("_"," ") if h else "no direction"
        before_side=before["possession"][0]
        last="loose" if before_side<0 else f'with {"our" if before_side==0 else "their"} #{before["possession"][1]}'
        gap=dist(projected(s,"ours",n,3),projected(s,"theirs",rival,3))
        choices=[f'{usual}={name}',f'R=release sprint now, keep {heading}']
        if (t+n)%2:
            choices.reverse()
        text=(f'Last tick the ball was {last}. Now @ #{n} has the first recorded control, {M+here[0]:.1f} m '
              f'from our goal. @ is sprinting with {heading} held, ball {dist(here,metres(s["ball"])):.1f} m '
              f'from @ at height {s["ball"][2]:.1f} m. Their #{rival} is {near:.1f} m away, projected '
              f'{gap:.1f} m away in 0.3 s at current velocities. '+" | ".join(choices))
    return dict(menu=text,active=n,opponent=rival,gap=near,previous=before["possession"])


def reconsider(game,t,usual,choose):
    key=speed(game,t,usual,choose)
    if not t:
        return key
    rows=game["decisions"]
    event=opening(game.setdefault("new_control_memory",{}),t,rows[t-1]["state"],rows[t]["state"],key)
    if not event or not event["menu"]:
        return key
    picked=choose(pair(GUIDE,event["menu"]))
    if picked not in (key,"R"):
        raise ValueError("Unlisted contested-touch control")
    game.setdefault("new_control_choices",[]).append(dict(tick=t,original=key,key=picked))
    return picked
