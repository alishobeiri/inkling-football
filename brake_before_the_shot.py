"""Ask whether to release held sprint when our outfielder reaches a central attacking duel."""
from math import dist

from hard_event_metrics import screened
from outlet_pass_intent import pair
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import projected, UNIT
from shot_preparation import M, metres


SYSTEM=("You defend the left goal with @. Sprint helps recover ground. Close to the carrier, easing off can "
        "help @ stay between the attacker and goal through a turn. Use speed when the runner can still escape. "
        "The direction remains held when sprint is released. Choose one displayed button."+BALANCED_SUFFIX)
COOLDOWN=60


def offer(state,usual):
    n=state["active"]
    side,shirt=state["possession"]
    if (state["score"][1] or state["mode"]!="normal" or not n or side==0 or usual not in UNIT or
        "sprint" not in state["sticky"] or state["ball"][2]>1.6):
        return
    ball=metres(state["ball"])
    if not 2<M+ball[0]<28 or abs(ball[1])>16:
        return
    me=metres(state["ours"][n])
    if dist(me,ball)>5:
        return
    if side<0:
        rival=min((dist(metres(p),ball),j) for j,p in enumerate(state["theirs"]) if j and state["theirs_active"][j])
        if rival[0]>4:
            return
        shirt=rival[1]
    if not shirt:
        return
    them=metres(state["theirs"][shirt])
    gap=dist(me,them)
    future=dist(projected(state,"ours",n,4),projected(state,"theirs",shirt,4))
    heading=held_key(state)
    if heading is None or gap>6:
        return
    backing=any(screened(state,j,shirt) for j,on in enumerate(state["ours_active"]) if j and j!=n and on)
    ball_status=f'Their #{shirt} has the ball' if side==1 else f'The ball is loose near their #{shirt}'
    return (f'{ball_status}, {M+ball[0]:.0f} m from our goal line. @ #{n} is sprinting '
            f'{KEY_TO_ACTION[heading].replace("_"," ")}, {gap:.1f} m from the runner and '
            f'{"goal-side of" if me[0]<them[0] else "upfield of"} them. At present velocities the gap in '
            f'0.4 s is {future:.1f} m. {"Another outfielder covers" if backing else "No other outfielder covers"} '
            f'the direct shot. {usual}=run {KEY_TO_ACTION[usual].replace("_"," ")} with sprint held | '
            f'R=release sprint and keep moving {KEY_TO_ACTION[heading].replace("_"," ")}')


def reconsider(game,t,key,choose):
    if t-game.get("last_braking_duel",-COOLDOWN)<COOLDOWN:
        return key
    text=offer(game["decisions"][t]["state"],key)
    if text is None:
        return key
    game["last_braking_duel"]=t
    chosen=choose(pair(SYSTEM,text))
    if chosen not in (key,"R"):
        raise ValueError("Unlisted defensive speed")
    return chosen
