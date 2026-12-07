"""Show direct and goal-side routes plus immediate passing and finishing alternatives."""
from math import hypot
from tactical_context import direction, xy
from decision_menu import options as field_options


def report(state):
    active = state["active"]
    me = xy(state["ours"][active])
    ball = xy(state["ball"])
    team,owner = state["possession"]
    description, general = field_options(state)
    if description.startswith("Our ") or description == "Teammate carries":
        return description + ". " + " | ".join(f"{k}={label}" for k,label in general)
    sprint = "sprint" in state["sticky"]
    gap = hypot(ball[0]-me[0],ball[1]-me[1])
    if team != 0:
        key = direction(ball,me)
        cover = direction((max(-.98,ball[0]-.065),ball[1]*.9),me)
        description = "Loose ball" if team==-1 else "Opponent carries"
        choices = [(key,"close down ball")]
        if team==1:
            choices.append((cover,"protect goal side"))
        if not sprint and gap>.09:
            choices.append(("r","start sprint"))
        if team==1 and gap<.040 and me[0]<=ball[0]+.008:
            choices.append(("t","slide from goal side"))
    else:
        shot_open = me[0]>.70 and abs(me[1])<.26
        description = "We carry in shooting corridor" if shot_open else "We carry outside shooting corridor"
        straight = "6" if me[0]<.76 else direction((.93,0),me)
        pressure_ahead = any(0 < xy(p)[0]-me[0] < .07 and abs(xy(p)[1]-me[1])<.035
                             for p,on in zip(state["theirs"],state["theirs_active"]) if on)
        choices = [(straight,"advance toward scoring position")]
        if shot_open:
            choices.append(("s","finish now"))
        if not sprint:
            choices.append(("r","start sprint"))
        description += ", lane " + ("challenged" if pressure_ahead else "open")
        choices += [(k,label) for k,label in general if "receiver" in label]
    grouped = {}
    for key,label in choices:
        grouped.setdefault(key,[]).append(label)
    return description + ". " + " | ".join(f"{k}={' and '.join(labels)}" for k,labels in grouped.items())
