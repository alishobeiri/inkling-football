"""Offer a first-touch recovery cue when the controlled shirt is likely to keep running away."""
from math import hypot

from concession_risk import messages as ranked
from passing_targets import held_key
from player_context import ACTION_KEYS, KEY_TO_ACTION
from tactical_context import direction, xy
from turnover_steps import VECTORS, component

GUIDE = ("You control @. We just lost the ball. Direction and sprint carry over from attack. "
         "If your next step will take you away, turn now. The closest defender can contest the ball. "
         "If another defender is closer, cover the passing lane to our goal on the left. Choose one listed button.")


def onset(rows,i):
    s = rows[i]["state"]
    n = s["active"]
    if not n or s["mode"]!="normal" or s["possession"][0]!=1:
        return False
    for j in range(i-1,max(-1,i-41),-1):
        old = rows[j]["state"]
        if old["mode"]!="normal" or old["score"]!=s["score"]:
            return False
        if old["possession"][0]!=-1:
            return old["possession"][0]==0
    return False


def facts(rows,i):
    s = rows[i]["state"]
    n = s["active"]
    ball,me = xy(s["ball"]),xy(s["ours"][n])
    velocity = xy(s["ours_direction"][n])
    gap = hypot(ball[0]-me[0],ball[1]-me[1])*54.4
    near = min(hypot(x-ball[0],y-ball[1])*54.4 for j,p in enumerate(s["ours"])
               if s["ours_active"][j] and j not in (0,n) for x,y in [xy(p)])
    held = VECTORS.get(held_key(s),(0.,0.))
    radial = component(velocity,me,ball)*54.4
    held_radial = component(held,me,ball)
    features = [radial,held_radial,hypot(*velocity)*54.4,min(gap,25),max(-15,min(15,near-gap)),
                int("sprint" in s["sticky"]),int(i>0 and rows[i-1]["state"]["active"]!=n),
                me[0]-ball[0], abs(ball[1]),radial*held_radial]
    return features,near,gap


def briefing(game,i):
    rows = game["decisions"]
    if not onset(rows,i):
        return None
    fields,near,gap = facts(rows,i)
    cfg = game["features"]["recovery_momentum"]
    linear = cfg["bias"] + sum(x*w for x,w in zip(fields,cfg["weights"],strict=True))
    if gap<1 or linear<cfg["threshold"]:
        return None
    s = rows[i]["state"]
    ball,me = xy(s["ball"]),xy(s["ours"][s["active"]])
    aid = near+1 < gap
    target = ball
    use_cover = cfg["strategy"]=="cover" and aid
    if use_cover:
        depth = min(.34,max(.07,ball[0]-me[0]))
        r = min(1.,depth/max(.001,hypot(ball[0]+1,ball[1])))
        target = (ball[0]-(ball[0]+1)*r,ball[1]*(1-r))
    k = direction(target,me)
    if k=="5":
        return None
    original = ranked(game,i)[-1]["content"].split("preference is ")[1][0]
    if k==original:
        return None
    labels = {original:"keep the current run" if original=="5" else KEY_TO_ACTION[original].replace("_"," "),
              k:KEY_TO_ACTION[k].replace("_"," ")+(" to cover the inside passing lane" if use_cover else " toward the ball")}
    keys = tuple(v for v in ACTION_KEYS if v in labels)
    lead = "A teammate is closer to the ball." if aid else "You are one of the nearest defenders."
    cue = "Their first touch after our attack. @'s momentum is carrying you away. "+lead+" "
    return cue+" | ".join(f"{v}={labels[v]}" for v in keys),keys


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["recovery_momentum"]["system"]),
                dict(role="user",content=cue[0])]
