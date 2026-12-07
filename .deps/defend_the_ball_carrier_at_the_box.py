"""Recognize an open-play carry approaching our penalty area using the current and earlier observations."""
from math import dist

from learn_when_to_keep_defensive_run import features
from short_pass_projection import projected
from shot_preparation import M, metres
from tactical_context import direction


def inside(point):
    return point[0] <= -M + 16.5 and abs(point[1]) <= 20.16


def opening(memory,t,s):
    side,shirt = s["possession"]
    if s["score"][1] or s["mode"]!="normal" or side==0 or memory.get("score")!=s["score"]:
        memory.pop("last_carrier",None)
        memory.pop("entered",None)
        memory["score"]=s["score"]
    if s["score"][1] or s["mode"]!="normal" or side!=1:
        return False
    ball=metres(s["ball"])
    now_inside=inside(ball)
    previous=memory.get("last_carrier")
    memory["last_carrier"]=(shirt,t)
    was_inside_or_alerted=memory.get("entered",False)
    if now_inside:
        memory["entered"]=True
    if (was_inside_or_alerted or not shirt or not s["active"] or not previous or previous[0]!=shirt
        or t-previous[1]>10 or t<memory.get("next_alert",0) or s["ball"][2]>1.5):
        return False
    dx,dy=metres(s["theirs_direction"][shirt])
    if not now_inside and not inside((ball[0]+6*dx,ball[1]+6*dy)):
        return False
    memory.update(entered=True,next_alert=t+50)
    return True


def options(s,usual):
    who=s["possession"][1]
    me=metres(s["ours"][s["active"]])
    target=projected(s,"theirs",who,5)
    goal=(-M,0)
    gap=max(.1,dist(target,goal))
    cover=tuple(x+(y-x)*min(3.,gap)/gap for x,y in zip(target,goal))
    return dict(usual=usual, switch="w", controlled_press="c", teammate_press="b", cover=direction(cover,me))


def geometry(s,usual):
    who=s["possession"][1]
    rival=metres(s["theirs"][who])
    future=projected(s,"theirs",who,6)
    # Movement across the front and side of the box can lead to different outlets.
    return [*features(s,usual), M+rival[0], future[0]-rival[0],
            abs(future[1])-abs(rival[1]), dist(metres(s["ours"][0]),rival)]
