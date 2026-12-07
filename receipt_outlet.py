"""Compare a runner's first controlled touch with a ground outlet in their current direction."""
from math import dist, hypot

from hard_first_touch import LABELS, situation
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT, projected
from shot_preparation import metres

SYSTEM = ("You control @. Our goal is left. On the first touch, see whether the player can run clear "
          "and whether a teammate can receive under less pressure. A short pass takes time to release. "
          "Choose one displayed button." + MENU_SUFFIX)


def read(rows, i, key):
    state = rows[i]["state"]
    if key not in "123456789rR" or state["possession"] != [0, state["active"]]:
        return
    f = situation(rows, i, key)
    if not f or f["phase"] != "receipt" or "pass" not in f["opts"]:
        return
    target = f["passing"]
    shirt = target["shirt"]
    me = metres(state["ours"][f["shirt"]])
    velocity = f["velocity"]
    heading = key if key in UNIT else f["head"]
    if not heading:
        return
    # A running player needs time to turn. Compare a short projection along the
    # current velocity with one made after leaning into the proposed direction.
    ux, uy = UNIT[heading]
    stride = min(.75, max(.25, f["speed"]))
    future = (me[0]+2*velocity[0]+2*stride*ux, me[1]+2*velocity[1]+2*stride*uy)
    opponents = [n for n,on in enumerate(state["theirs_active"]) if on]
    rival = f["rival"]
    nearest_carry = min(dist(future, projected(state,"theirs",n,4)) for n in opponents)
    rec = projected(state,"ours",shirt,4)
    dx,dy = rec[0]-f["ball"][0],rec[1]-f["ball"][1]
    length = max(.1,hypot(dx,dy))
    opponent = metres(state["theirs"][rival])
    ball = f["ball"]
    along = ((opponent[0]-ball[0])*dx+(opponent[1]-ball[1])*dy)/length
    across = abs((opponent[0]-ball[0])*dy-(opponent[1]-ball[1])*dx)/length
    alignment = (velocity[0]*dx+velocity[1]*dy)/(max(.05,f["speed"])*length)
    receiver_motion = metres(state["ours_direction"][shirt])
    receiver_gap = min(dist(metres(state["ours"][shirt]),metres(state["theirs"][n])) for n in opponents)
    cover = sum(1 for n,on in enumerate(state["ours_active"]) if on and n not in (0,f["shirt"]) and
                state["ours"][n][0] < state["ball"][0] and abs(metres(state["ours"][n])[1]-ball[1])<12)
    x = [ball[0], abs(ball[1]), f["gap"], f["miss"], f["x"][3], f["speed"], nearest_carry, 
         target["lane"], target["room"], target["gain"], length, along, across, alignment, 
         receiver_gap, receiver_motion[0], cover, f["x"][10], f["x"][11], int(key in UNIT),
         nearest_carry-f["gap"], target["room"]-receiver_gap]
    return dict(f=f, x=x, carry=nearest_carry, cover=cover, receiver_gap=receiver_gap)


def gain(info, model):
    return model["bias"]+sum(w*max(-3,min(3,(x-m)/s)) for x,m,s,w in
                             zip(info["x"],model["mean"],model["scale"],model["weights"],strict=True))


def choice(rows, i, key, cfg):
    info = read(rows,i,key)
    if not info:
        return
    if any(r.get("target_comparison",{}).get("receipt_outlet") for r in rows[max(0,i-12):i]):
        return
    f=info["f"];p=f["passing"];s=rows[i]["state"]
    if cfg["variant"]=="learned":
        if gain(info,cfg["model"]) <= cfg["cutoff"]:
            return
    elif f["gap"]>2.2:
        return
    options=[f"{key}={LABELS[key].replace('_',' ')}",f"p=short pass on your current heading"]
    if (s["steps_left"]+s["active"])%2:options.reverse()
    text=(f"First touch for @ #{f['shirt']}, {54.4+f['ball'][0]:.0f} m from our end line. "
          f"Nearest opponent #{f['rival']} is {f['gap']:.1f} m from the ball. "
          f"On the proposed run the nearest defender projects {info['carry']:.1f} m away in 0.4 s. "
          f"Other outfielders covering behind you in this channel: {info['cover']}. "
          f"Short pass projects to #{p['shirt']} ({p['role']}), {p['gain']:+.0f} m upfield. "
          f"Defender clearance along the pass {p['lane']:.1f} m. Receiver space now {info['receiver_gap']:.1f} m, "
          f"projected at arrival {p['room']:.1f} m. " + " | ".join(options))
    return text,dict(receipt_outlet="receipt",kind="pass",original=key,move="p")
