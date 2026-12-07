"""Show first-touch finishes, projected defensive interceptions and options for the goalkeeper."""
from math import hypot
from tactical_context import direction, xy
from decision_menu import options as passing_options


def report(state):
    active = state["active"]
    team, owner = state["possession"]
    me = xy(state["ours"][active])
    ball = xy(state["ball"])
    gap = hypot(ball[0]-me[0], ball[1]-me[1])
    opponents = [xy(p) for i,p in enumerate(state["theirs"]) if state["theirs_active"][i]]
    nearest_to_ball = min((hypot(x-ball[0],y-ball[1]) for x,y in opponents),default=2)
    sprint = "sprint" in state["sticky"]
    keeper = state["ours_roles"][active] == 0
    shot_ready = me[0]>.65 and abs(me[1])<.26
    theirs_keeper = xy(state["theirs"][0])
    keeper_out = theirs_keeper[0] < .78 and me[0] > .55 and abs(me[1]) < .19
    mode = state["mode"]
    choices = []
    desc = ""
    if mode != "normal":
        us = min(hypot(x-ball[0],y-ball[1]) for i,p in enumerate(state["ours"])
                 if state["ours_active"][i] for x,y in [xy(p)])
        if team == 0 or (team == -1 and us <= nearest_to_ball):
            desc = "Our " + mode
            choices = [("p","short restart"), ("l","long distribution"), ("h","lofted delivery"), ("s","shoot")]
    if not choices and team != 0:
        if keeper and ball[0]<-.62 and state["ball_direction"][0]<-.006:
            vx,vy = xy(state["ball_direction"])
            projected = ball[1]+vy*min(16,max(0,(me[0]-ball[0])/vx))
            shift = max(-.066,min(.066,projected))-me[1]
            cross = "x" if abs(shift)<.012 else "2" if shift>0 else "8"
            desc = "Goalkeeper facing a shot"
            choices = [(cross,"cover shot crossing point"),(direction(ball,me),"charge the ball")]
        elif team == -1:
            desc = "Loose ball"
            choices = [(direction(ball,me),"meet ball")]
            if shot_ready and gap<.066 and state["ball"][2]<1.25 and nearest_to_ball>gap*.85:
                choices.append(("s","first-time finish"))
            if not sprint and gap>.09:
                choices.append(("r","start sprint"))
        else:
            vel = xy(state["theirs_direction"][owner])
            lead = min(10,gap/.017)
            dest = (max(-.99,min(.99,ball[0]+lead*vel[0])),max(-.63,min(.63,ball[1]+lead*vel[1])))
            desc = "Defending"
            tackle = direction(dest,me)
            cover = direction((max(-.98,dest[0]-.075),dest[1]*.88),me)
            choices = [(tackle,"intercept carrier's run"),(cover,"screen passing lane")]
            if not sprint and gap>.09:
                choices.append(("r","start sprint"))
            if ball[0]<-.71 and gap < .032 and me[0] <= ball[0]+.005:
                choices.append(("t","emergency slide"))
    if not choices and team == 0:
        if owner != active:
            desc,choices = passing_options(state)
        elif keeper and me[0]<-.65:
            desc = "Our goalkeeper in possession"
            choices = ([("h","clear upfield"),("p","short distribution")] if "right" in state["sticky"] else
                       [("6","face upfield"),("h","clear under pressure")])
        else:
            direct = "6" if me[0]<.66 else direction((.93,0),me)
            blocked = any(.0 < x-me[0] < .07 and abs(y-me[1])<.035 for x,y in opponents)
            desc = "Attacking, " + ("defender ahead" if blocked else "space ahead")
            choices = [(direct,"drive toward goal")]
            if shot_ready or keeper_out:
                choices.append(("s","finish at goal"))
            if not sprint:
                choices.append(("r","start sprint"))
            _, outlets = passing_options(state)
            choices.extend((k,label) for k,label in outlets if "receiver" in label)
            if me[0]>.76 and abs(me[1])>.22:
                inside = any(x>.60 and abs(y)<.20 for n,p in enumerate(state["ours"])
                             if n!=active and state["ours_active"][n] for x,y in [xy(p)])
                if inside:
                    choices.append(("h","cross for central teammate"))
    grouped = {}
    for key,label in choices:
        grouped.setdefault(key,[]).append(label)
    if len(grouped)==1 and "5" not in grouped:
        grouped["5"]=["keep held controls"]
    return desc + ". " + " | ".join(f"{k}={' and '.join(v)}" for k,v in grouped.items())
