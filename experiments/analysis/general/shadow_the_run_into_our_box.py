"""Give the controlled defender a choice of holding the current assignment or covering the runner."""
from math import dist

from defend_the_ball_carrier_at_the_box import inside, opening, options
from defensive_switch import SWITCH_RULES
from hard_event_metrics import screened
from keeper_support import open_square_pass
from outlet_pass_intent import pair
from phase_controls import keys_for
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import projected
from shot_preparation import M, metres


SYSTEM=("You control the outfielder marked @ and defend the left goal. Their ball carrier is approaching "
        "our penalty area. Keep the shooting lane covered, delay the runner if help is arriving, and preserve "
        "cover for a square pass. Read whether @ can handle the runner or another defender already has him. "
        "Choose the next displayed button. "+SWITCH_RULES+BALANCED_SUFFIX)


def menu(s,key):
    n=s["active"]
    who=s["possession"][1]
    me=metres(s["ours"][n])
    them=metres(s["theirs"][who])
    gap=dist(me,them)
    alternate=options(s,key)["cover"]
    if alternate==key or gap>15:
        return
    other_gap,other=min((dist(projected(s,"ours",i,5),projected(s,"theirs",who,5)),i)
                         for i,on in enumerate(s["ours_active"]) if i and i!=n and on)
    shooters=[f"#{i}" for i,on in enumerate(s["ours_active"]) if i and on and screened(s,i,who)]
    screen=", ".join(shooters) if shooters else "none"
    location="inside our penalty area" if inside(them) else "approaching our penalty area"
    controls=keys_for(False,True)
    return (f'Their #{who} is carrying {location}, {M+them[0]:.1f} m from our goal line. '
            f'@ #{n} is {gap:.1f} m from him and {"goal-side" if me[0]<them[0] else "upfield"} of him. '
            f'On current runs in 0.5 s, @ is {dist(projected(s,"ours",n,5),projected(s,"theirs",who,5)):.1f} m '
            f'from him and our #{other} is {other_gap:.1f} m away. The current shooting lane is screened by {screen}. '
            f'{"An open" if open_square_pass(s) else "No clear"} square pass is visible. '
            f'{key}=continue {controls[key].replace("_"," ")} | {alternate}=move {controls[alternate].replace("_"," ")} '
            f'toward a point three metres goal-side of the projected runner'),alternate


def reconsider(game,t,key,choose):
    s=game["decisions"][t]["state"]
    arrived=opening(game.setdefault("box_entry_memory",{}),t,s)
    prior=game.get("box_cover_review")
    follow=(prior and t==prior["review"] and s["mode"]=="normal" and not s["score"][1]
            and s["active"]==prior["defender"] and s["possession"]==[1,prior["carrier"]])
    if not arrived and not follow:
        return key
    offer=menu(s,key)
    if offer is None:
        return key
    text,alternate=offer
    choice=choose(pair(SYSTEM,text))
    if choice not in (key,alternate):
        raise ValueError("Unlisted box entry input")
    if arrived and choice!=key:
        game["box_cover_review"]=dict(review=t+4,defender=s["active"],carrier=s["possession"][1])
    return choice
