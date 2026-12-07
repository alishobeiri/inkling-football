"""A compact football observation with named, state-dependent movement and pass options."""
from math import cos, hypot, pi, sin

from tactical_context import KEYS, direction, lane_gap, xy


def prompt(tactics):
    return ("You are @, the active footballer in 11v11. Score in the right goal and protect the left. "
            "The current observation gives candidate actions as KEY=effect. Pick one key. Native controls: "
            "numeric keypad directions (5 holds current controls), p short pass, l long pass, h high pass, "
            "s shot, r sprint, R stop sprinting, d dribble, D stop dribbling, t slide, x stop movement. "
            "Direction and sprint persist. Nearby opponents can take the ball off a carrier.\n"+tactics)


def options(state):
    from player_context import ACTION_KEYS, ACTIONS
    active = state["active"]
    me = xy(state["ours"][active])
    ball = xy(state["ball"])
    ours = [(i,xy(p)) for i,p in enumerate(state["ours"]) if state["ours_active"][i]]
    opponents = [xy(p) for i,p in enumerate(state["theirs"]) if state["theirs_active"][i]]
    held = next((k for k,a in zip(ACTION_KEYS[1:9],ACTIONS[1:9]) if a in state["sticky"]), None)
    sprint = "sprint" in state["sticky"]
    team,owner = state["possession"]
    mode = state["mode"]
    if mode != "normal":
        us = min(hypot(x-ball[0],y-ball[1]) for _,(x,y) in ours)
        them = min((hypot(x-ball[0],y-ball[1]) for x,y in opponents), default=2)
        if team == 0 or (team == -1 and us <= them):
            return "Our " + mode, [("p","short restart"),("h","lofted delivery"),("l","long distribution"),("s","shoot")]
    if team != 0:
        gap = hypot(ball[0]-me[0],ball[1]-me[1])
        vx,vy = xy(state["ball_direction"] if team == -1 else state["theirs_direction"][owner])
        look = min(12,max(1,int(gap/.017)))
        target = (max(-.99,min(.99,ball[0]+vx*look)), max(-.63,min(.63,ball[1]+vy*look)))
        intercept = direction(target,me)
        cover = direction((max(-.97,target[0]-.085),target[1]*.88),me)
        if team == -1:
            desc = "Loose ball"
            opts = [(intercept,"intercept its path"),(direction(ball,me),"approach its current spot")]
        else:
            desc = "Defending, " + ("goal-side" if me[0]<ball[0] else "recovering from behind")
            opts = [(intercept,"challenge carrier"),(cover,"cover route to our goal")]
            if gap < .040 and me[0] < ball[0] + .008:
                opts.append(("t","slide within reach"))
        if not sprint and held in (intercept,cover) and gap > .085:
            opts.append(("r","accelerate on current heading"))
        if sprint and gap < .03:
            opts.append(("R","slow for close control"))
        return desc, opts
    if owner != active:
        support = direction((min(.89,ball[0]+.18),-.17 if ball[1]>0 else .17),me)
        return "Teammate carries", [(support,"offer a forward passing lane"),("5","keep current run")]
    pressure = min((hypot(x-me[0],y-me[1]) for x,y in opponents),default=2)
    dist = hypot(1-me[0],me[1])
    keeper = xy(state["theirs"][0])
    finishing = (dist < .30 and abs(me[1]) < .22) or (dist < .45 and abs(me[1]) < .20 and keeper[0]<.82)
    desc = "On ball, " + ("shooting range" if finishing else "outside shooting range")
    desc += ", " + ("pressed" if pressure < .075 else "in space")
    their_line = sorted((p[0] for p in opponents), reverse=True)
    onside = max(0, ball[0], their_line[1] if len(their_line)>1 else 1)
    receivers = []
    for i,(x,y) in ours:
        dx,dy = x-me[0], y-me[1]
        length = hypot(dx,dy)
        if i in (0,active) or x > onside+.001 or dx < -.13 or not .06 < length < .66:
            continue
        near = min((hypot(x-ox,y-oy) for ox,oy in opponents),default=2)
        lane = lane_gap(me,(x,y),opponents)
        if lane < .022+.04*length or near < .048:
            continue
        score = dx + .55*min(.20,lane) + .45*min(.18,near) - .15*length
        receivers.append((score,dx,length,direction((x,y),me)))
    opts = []
    if finishing:
        opts.append(("s","shoot at goal"))
    if receivers:
        _,dx,length,k = max(receivers)
        who = "forward receiver" if dx > .045 else "supporting receiver"
        if held == k:
            opts.append(("p" if length < .30 else "l", "pass now to open "+who))
        else:
            opts.append((k,"face open "+who))
    advances = []
    for i,k in enumerate(KEYS):
        dx,dy = cos(i*pi/4), sin(i*pi/4)
        tip = (me[0]+.13*dx, me[1]+.13*dy)
        if abs(tip[0]) > 1.00 or abs(tip[1]) > .62:
            continue
        space = min(.15,lane_gap(me,tip,opponents))
        progress = dist - hypot(1-tip[0],tip[1])
        advances.append((space+.95*progress,k))
    advance = max(advances)[1] if advances else direction((1,0),me)
    opts.append((advance,"carry through open lane"))
    if not sprint and held == advance and pressure > .095:
        opts.append(("r","accelerate through space"))
    if sprint and pressure < .05:
        opts.append(("R","slow for close control"))
    if not finishing and me[0] > .52:
        opts.append(("s","attempt a long shot"))
    return desc, opts


def report(state):
    description, choices = options(state)
    grouped = {}
    for key,label in choices:
        grouped.setdefault(key,[]).append(label)
    return description + ". " + " | ".join(f"{key}={' and '.join(labels)}" for key,labels in grouped.items())
