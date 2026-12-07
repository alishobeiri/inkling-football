"""Read the carrier, nearest defender and goalkeeper as an opponent approaches our box."""
from math import dist
import re

from tactical_context import xy


def eligible(mode, facts):
    if mode == "slide":
        return facts["projected"] <= 3.5
    if mode == "press":
        return facts["active"] <= 12
    return True


def allowed(f, subset):
    if subset == "unscreened":
        return f["lane"] > 3.5
    if subset == "in_support":
        return f["nearest"] <= 3 and f["active"] > f["nearest"]+2
    if subset == "chasing":
        return f["active"] <= 5 and not f["goal_side"]
    return True


def release_due(mode, age, start, s):
    if mode in ("tap_support","track_support"):
        return (age >= (1 if mode == "tap_support" else 8) or s["mode"] != "normal" or
                s["possession"][0] == 0 or s["active"] != start["active"])
    if mode == "keeper":
        return age >= 12 or s["mode"] != "normal" or s["possession"][0] == 0
    return age >= 8 or s["mode"] != "normal" or s["possession"][0] == 0 or s["active"] != start["active"]


def support(s):
    carrier = s["possession"][1]
    x,y = xy(s["theirs"][carrier])
    vx,vy = xy(s["theirs_direction"][carrier])
    # Native team pressure seeks an AI-controlled outfielder near the carrier's 0.24 s
    # projected run, one metre toward our goal. Rounded observations make the shirt an estimate.
    target = (x+2.4*vx-1/54.4,y+2.4*vy)
    outfield = {n:xy(p) for n,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if n and on}
    gap,shirt = min((dist(pos,target)*54.4,n) for n,pos in outfield.items() if n!=s["active"])
    ball = xy(s["ball"])
    dx,dy = -1-ball[0],-ball[1]
    covered = False
    for n,(px,py) in outfield.items():
        if n == shirt:
            continue
        u,v = px-ball[0],py-ball[1]
        along = (u*dx+v*dy)/max(1.e-6,dx*dx+dy*dy)
        if 0<along<1 and dist((u,v),(dx*along,dy*along))*54.4<4:
            covered = True
            break
    return dict(helper=shirt,helper_gap=gap,helper_role=s["ours_roles"][shirt],reserve_cover=covered)


def situation(s):
    side, carrier = s["possession"]
    if s["mode"] != "normal" or side != 1 or carrier <= 0 or not s["active"]:
        return None
    ball = xy(s["ball"])
    depth, width = (1 + ball[0])*54.4, abs(ball[1])*54.4
    speed = xy(s["theirs_direction"][carrier])
    if not 4 <= depth <= 26 or width > 17 or speed[0]*54.4 >= -.14:
        return None
    keeper = xy(s["ours"][0])
    gap = dist(ball, keeper)*54.4
    if not 4 <= gap <= 23:
        return None
    me = xy(s["ours"][s["active"]])
    run = xy(s["ours_direction"][s["active"]])
    dx, dy = keeper[0]-ball[0], keeper[1]-ball[1]
    lane = 35.
    nearest = 100.
    for shirt, (p,on) in enumerate(zip(s["ours"],s["ours_active"])):
        if not shirt or not on:
            continue
        x, y = xy(p)
        x, y = x-ball[0], y-ball[1]
        nearest = min(nearest, dist((x,y),(0,0))*54.4)
        along = (x*dx+y*dy)/(dx*dx+dy*dy)
        if 0 < along < 1:
            lane = min(lane, dist((x,y),(along*dx,along*dy))*54.4)
    close = min(dist((me[0]+t*run[0],me[1]+t*run[1]),
                     (ball[0]+t*speed[0],ball[1]+t*speed[1]))*54.4 for t in range(5))
    return dict(depth=depth, width=width, keeper=gap, keeper_depth=(1+keeper[0])*54.4,
                active=dist(me,ball)*54.4, nearest=nearest, lane=lane, projected=close,
                goal_side=me[0] <= ball[0], approach=-speed[0]*54.4)


def opening(rows, i):
    current = rows[i]["state"]
    values = situation(current)
    if values is None:
        return None
    # One decision per approach. A completed regain or a restart starts a new play.
    for j in range(i-1, max(-1,i-31),-1):
        s = rows[j]["state"]
        if s["score"] != current["score"] or s["mode"] != "normal" or s["possession"][0] == 0:
            break
        if situation(s) is not None:
            return None
    return values


def predictors(f):
    return [f["depth"]/15, f["width"]/10, f["keeper"]/15, min(18,f["keeper_depth"])/10,
            min(f["active"],15)/8, min(f["nearest"],10)/5, min(f["lane"],8)/4,
            min(f["projected"],12)/6, float(f["goal_side"]), f["approach"],
            float(allowed(f,"chasing")), float(allowed(f,"in_support")), float(allowed(f,"unscreened"))]


def recommended(f, config):
    if "models" not in config:
        mode = config["mode"]
        return mode if eligible(mode,f) and allowed(f,config["subset"]) else None
    xs = predictors(f)
    best, result = config["margin"], None
    for mode, model in config["models"].items():
        if eligible(mode,f):
            score = model["bias"] + sum(a*b for a,b in zip(model["weights"],xs,strict=True))
            if score > best:
                best, result = score, mode
    return result


def briefing(game, i):
    from phase_controls import keys_for
    from player_context import messages_at
    rows = game["decisions"]
    s = rows[i]["state"]
    cfg = game["features"]["box_approach"]
    sticky = next((v for v in ("keeper_rush","pressure") if v in s["sticky"]),None)
    if sticky:
        mode, command, release = ("keeper","g","G") if sticky == "keeper_rush" else ("press","c","C")
        # Only this prompt can initiate either call. Use the last actual command, including across
        # shirt changes, so an outfielder can still make ordinary decisions while it is held.
        prev = next((j for j in range(i-1,max(-1,i-20),-1) if rows[j].get("reply") == command),None)
        if prev is None or release_due(mode,i-prev,rows[prev]["state"],s):
            label = "release the keeper call" if mode == "keeper" else "release player pressure"
            return f"The call has ended. {release}={label}", (release,), "release"
        return None
    f = opening(rows,i)
    if f is None:
        return None
    mode = recommended(f,cfg)
    if mode is None:
        return None
    features = game["features"].copy()
    del features["box_approach"]
    parent = messages_at(dict(game, features=features),i)[-1]["content"]
    if "preference is " not in parent:
        return None
    keys = re.findall(r"(?:^|\s)([^\s=]+)=",parent)
    if len(keys) != 2:
        return None
    actions = keys_for(True,True,True)
    key, description = {"keeper":("g","call the keeper to close the angle"),"press":("c","press their carrier with @"),
                        "slide":("t","slide across their next touch")}[mode]
    choices = {k:actions[k].replace("_"," ") for k in keys}
    choices[key] = description
    mark = "goal-side" if f["goal_side"] else "chasing back"
    distance = "within 3 m" if f["active"] <= 3 else "3-7 m away" if f["active"] <= 7 else "over 7 m away"
    lane = "An outfielder covers the direct route" if f["lane"] <= 3.5 else "The route to the keeper is open"
    text = (f"Their carrier is approaching our box. @ is {mark}, {distance}. {lane}. "
            f"Similar positions favor {description}. " + " | ".join(f"{k}={v}" for k,v in choices.items()))
    return text, tuple(choices), mode


def messages(game,i):
    cue = briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["box_approach"]["system"]),
                dict(role="user",content=cue[0])]
