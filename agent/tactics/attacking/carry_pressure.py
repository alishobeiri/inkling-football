"""Describe an approaching tackle and an available passing outlet before losing possession."""
from math import hypot

from concession_risk import messages as ranked
from onside_passing import margin
from passing_targets import held_key, receiver_on_heading, receivers
from player_context import ACTION_KEYS, KEY_TO_ACTION
from tactical_context import KEYS, lane_gap, xy

GUIDE = ("You control @. Our goal is left. You have the ball in or near our half and an opponent is closing "
         "across your current run. An interception here can leave our back line exposed. Find a short "
         "pass out of pressure if you can still get it away. Press a direction to aim and p to pass. "
         "Choose one displayed button.")


def pressure(s):
    n = s["active"]
    if (not n or s["mode"] != "normal" or s["possession"] != [0,n]
            or not -.87 < s["ball"][0] < .16):
        return None
    head = held_key(s)
    if head not in ("6","9","3"):
        return None
    mx,my = xy(s["ours"][n])
    vx,vy = xy(s["ours_direction"][n])
    if vx*54.4 < .06:
        return None
    best = None
    for i,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])):
        if not on or not i:
            continue
        ox,oy = xy(p)
        dx,dy = (ox-mx)*54.4,(oy-my)*54.4
        gap = hypot(dx,dy)
        if dx < -1 or not 1.3 < gap < 7:
            continue
        ux,uy = xy(s["theirs_direction"][i])
        rx,ry = (vx-ux)*54.4,(vy-uy)*54.4
        t = min(6.,max(0.,(rx*dx+ry*dy)/max(.0001,rx*rx+ry*ry)))
        if t < 1 or hypot(dx-rx*t,dy-ry*t)>1.9 or gap-hypot(dx-rx*t,dy-ry*t)<.5:
            continue
        if best is None or gap < best:
            best = gap
    return best


def outlet(rows,i,head,only_current=False):
    s = rows[i]["state"]
    mx,my,targets = receivers(s,rows[i-1]["state"] if i else None)
    rivals = [xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    best = None
    for k in ((head,) if only_current else KEYS):
        n,x,y = receiver_on_heading(mx,my,targets,k,.16)
        length = hypot(x-mx,y-my)*54.4
        if not n or margin(s,n)>-.75 or not 4<length<=23 or x<mx-.20:
            continue
        space = min(hypot(x-ox,y-oy) for ox,oy in rivals)*54.4
        lane = lane_gap((mx,my),(x,y),rivals)*54.4
        if lane<2 or space<3.5:
            continue
        value = min(lane,6)+.5*min(space,8)-.1*length+.2*(x-mx)*54.4+3*(k==head)
        if best is None or value>best[0]:
            best = value,k,n
    return best


def initial(game,i):
    rows = game["decisions"]
    s = rows[i]["state"]
    gap = pressure(s)
    if gap is None:
        return None
    head = held_key(s)
    base = ranked(game,i)[-1]["content"].split("preference is ")[1][0]
    if base not in (head,"r","5"):
        return None
    instant = game["features"]["carry_pressure"]["mode"] == "immediate"
    option = outlet(rows,i,head,only_current=instant)
    if option is None:
        return None
    return base,head,option[1],option[2],gap


def briefing(game,i):
    rows = game["decisions"]
    s = rows[i]["state"]
    n = s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n]:
        return None
    previous = rows[i-1] if i else None
    head = held_key(s)
    if (game["features"]["carry_pressure"]["mode"]=="outlet" and head and previous
            and previous.get("reply")==head and previous["state"]["active"]==n
            and previous["state"]["possession"]==[0,n] and held_key(previous["state"])!=head):
        old = initial(game,i-1)
        if old and old[2]==head:
            now = outlet(rows,i,head,only_current=True)
            if now and old[3]==now[2]:
                return ("You aimed away from the tackler. The short lane to your teammate is still open. "
                        "5=carry on this heading | p=pass to the open teammate",("5","p"))
    info = initial(game,i)
    if info is None:
        return None
    base,head,aim,_,gap = info
    labels = {base: "keep running forward with the ball"}
    if head==aim:
        labels["p"] = "play the open short pass now"
    else:
        labels[aim] = "aim "+KEY_TO_ACTION[aim].replace("_"," ")+" for a short pass away from pressure"
    keys = tuple(k for k in ACTION_KEYS if k in labels)
    distance = "under 3 m" if gap<3 else "3–5 m" if gap<5 else "5–7 m"
    return f"An opponent {distance} away is closing across your run. "+" | ".join(f"{k}={labels[k]}" for k in keys),keys


def messages(game,i):
    cue = briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["carry_pressure"]["system"]),
                dict(role="user",content=cue[0])]
