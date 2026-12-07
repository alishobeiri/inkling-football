"""Describe two controls in fixed order using their football effects and the visible situation."""
from math import cos,hypot,pi,sin
from demonstration_context import measurements
from demonstration_scout import scores,weights
from player_context import ACTION_KEYS,KEY_TO_ACTION
from tactical_context import KEYS

TACTICS=("Control @ in 11v11. Attack the right goal and keep a clean sheet. "
         "The two displayed controls are in a fixed button order. Their descriptions compare the direction "
         "you would run with the next touch, marker or passing lane. Pick the button for this situation. "
         "You may choose any of the 19 native keys. A kick can be aimed on the following tick; movement and sprint persist.")
UNIT={k:(cos(i*pi/4),sin(i*pi/4)) for i,k in enumerate(KEYS)}


def relation(k,dx,dy,target):
    norm=hypot(dx,dy)
    if norm<.3:
        return target+" here"
    ux,uy=UNIT[k]
    alignment=(ux*dx+uy*dy)/norm
    if alignment>.66:return "toward "+target
    if alignment<-.35:return "away from "+target
    return "across "+target


def describe(f,pair):
    carrier=f["@ owns ball"]
    near_goal=hypot(54.4+f["ball upfield from centre"],f["ball below centre"])<24
    if not f["open play"]:
        phase=next((mode for mode in ("corner","free kick","goal kick","throw in","penalty","kickoff") if f[mode]),"restart")
        header=phase.capitalize()+(" near our goal." if near_goal else ".")
    elif carrier:
        close=f["nearest defender distance"]<4
        zone="in shooting range" if f["distance to their goal"]<24 else "in our half" if f["@ upfield from centre"]<0 else "in their half"
        header=f"@ carries {zone}, "+("under pressure." if close else "with space.")
    else:
        phase="Our teammate carries" if f["we own ball"] else "Their carrier" if f["opponent owns ball"] else "Loose ball"
        gap="within 3 m" if f["distance from @ to ball"]<3 else "3–8 m away" if f["distance from @ to ball"]<8 else "over 8 m away"
        cover="goal-side" if f["ball ahead of @"]>=0 else "chasing back"
        header=f"{phase}{' near our goal' if near_goal else ''}, {gap}. @ is {cover}."
    def effect(k):
        if k in UNIT:
            if carrier:
                result=relation(k,f["defender ahead of @"],f["defender below @"],"marker") if f["nearest defender distance"]<5 else relation(k,54.4-f["@ upfield from centre"],-f["@ below centre"],"goal")
            else:
                result=relation(k,f["ball ahead of @ in four ticks"],f["ball below @ in four ticks"],"projected touch")
            return result+(", already held" if f["direction held "+k] else "")
        if k in ("p","l","h"):
            if not carrier:
                return "queue a kick before the touch"
            lane="open" if f["receiver lane clearance"]>3 else "contested"
            return f"outlet lane {lane}"
        if k=="s":
            if not carrier:return "queue a strike or clearance"
            return "shooting lane "+("clear" if f["goalward lane clearance"]>3 else "blocked")
        if k=="r":return "sprint already on" if f["sprint held"] else "accelerate along held direction"
        if k=="R":return "ease off the sprint" if f["sprint held"] else "sprint already off"
        if k=="t":return "within tackling distance" if f["distance from @ to ball"]<2.5 else "ball beyond immediate reach"
        if k=="5":return "continue sprinting" if f["sprint held"] else "keep present controls"
        return KEY_TO_ACTION[k].replace("_"," ")
    return header+" "+" | ".join(f"{k}={KEY_TO_ACTION[k].replace('_',' ')} ({effect(k)})" for k in pair)


def messages(game,index):
    rows=game["decisions"];s=rows[index]["state"]
    f=measurements(s,rows[max(0,index-4):index])
    info=game["features"]["demonstration_scout"]
    values=scores(f,weights(info["path"],info["sha256"]))
    pair=[ACTION_KEYS[i] for i in sorted(values.argsort()[::-1][:2])]
    return [dict(role="system",content=game["system_prompt"]),dict(role="user",content=describe(f,pair))]
