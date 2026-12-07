"""Let Inkling break close recovery decisions using the local play and both buttons."""
from math import dist
import numpy as np

from action_availability import ranked_scores
from demonstration_scout import weights
from passing_targets import held_key
from player_context import ACTION_KEYS, KEY_TO_ACTION
from recovery_sequence import inputs, preference, start_of_recovery
from sampling_protocol import BALANCED_SUFFIX
from tactical_context import xy

SYSTEM = ("You are @. We defend the left goal and attack right. Both buttons are plausible. Pick "
          "using the current pressure, your heading and the moving ball. A kick is aimed along your "
          "held direction. A movement button changes that direction. Protect the first touch and help "
          "the next teammate collect the ball. Reply with one button."+BALANCED_SUFFIX)


def question(rows, i, start, pair):
    s = rows[i]["state"]
    n = s["active"]
    ball = xy(s["ball"])
    me = xy(s["ours"][n])
    opponents = [xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    rival = min(opponents,key=lambda p:dist(p,me))
    gap = dist(rival,me)*54.4
    if s["possession"]==[0,n]:
        phase = "First touch after winning it." if i==start else "You have the ball."
        if gap < 3:
            pressure = "Opponent at your back." if rival[0] < me[0] else "Opponent blocks the way upfield."
        else:
            pressure = "You have room for the next touch."
        aim = held_key(s)
        heading = ("Your aim points back toward our end." if aim in ("1","4","7") else
                   "Your aim points upfield." if aim in ("3","6","9") else "Your aim is sideways or released.")
        facts = phase+" "+pressure+" "+heading
    else:
        speed = xy(s["ball_direction"])
        target = (ball[0]+3*speed[0],ball[1]+3*speed[1])
        closer = dist(me,target)<=min(dist(p,target) for p in opponents)
        ahead = target[0] >= me[0]
        facts = ("You are off the ball. In three ticks it projects "+("upfield" if ahead else "goal-side")
                 +" of you. "+("You are closer to that point." if closer else "An opponent is closer to that point."))
    labels = [f"{k}={KEY_TO_ACTION[k].replace('_',' ')}" for k in sorted(pair)]
    return facts+" "+" | ".join(labels)


def close_choice(rows,i,start,fs):
    cfg, old = fs["recovery_read"], fs["demonstration_scout"]
    x,prior = inputs(rows, i, start, weights(old["path"],old["sha256"]))
    estimates = preference(x,prior,weights(cfg["path"],cfg["sha256"]))
    scores = ranked_scores(rows[i]["state"],estimates,fs.get("action_availability"))
    a,b = np.argsort(-scores)[:2]
    if scores[a]-scores[b]>cfg["margin"]:
        return None
    pair = (ACTION_KEYS[a],ACTION_KEYS[b])
    return question(rows,i,start,pair),pair


def messages(game,index):
    rows = game["decisions"]
    start = start_of_recovery(rows,index)
    if start is not None and (q:=close_choice(rows,index,start,game["features"])):
        return [dict(role="system",content=game["features"]["recovery_read"]["system"]),
                dict(role="user",content=q[0])]
