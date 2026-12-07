"""Show the defender an early chance to clear a loose ball rolling toward our posts."""
from math import dist
from goalbound_reception import read
from sampling_protocol import MENU_SUFFIX
from tactical_context import xy

SYSTEM=("You control @. We defend the left goal. If the ball is rolling toward our posts and a striker is "
        "chasing, you may try to clear with the shoot button on your next touch. Braking may let you "
        "control a ball you can reach first. Choose one displayed button."+MENU_SUFFIX)
SCOPE={"depth":20,"height":1.5,"reach":3}

def threat(s):
    if not read(s,SCOPE):return False
    ball=xy(s["ball"])
    return any(dist(xy(p),ball)*54.4<=4 for p,on in zip(s["theirs"],s["theirs_active"]) if on)

def briefing(game,i):
    rows=game["decisions"];s=rows[i]["state"]
    if not threat(s):return
    # One offer at the start of this chase. A short ownership flicker is common in a running duel.
    for j in range(i-1,max(-1,i-13),-1):
        prev=rows[j]["state"]
        if prev["active"]!=s["active"] or prev["score"]!=s["score"] or prev["mode"]!="normal":break
        if threat(prev):return
    buttons=["s=try a first-time clearance"]
    if "sprint" in s["sticky"]:buttons.append("R=release sprint to control the touch")
    buttons.append("5=continue tracking the ball")
    return ("The loose ball is heading toward our goalmouth. You and their runner are racing to it. "
            +" | ".join(buttons))

def messages(game,i):
    cue=briefing(game,i)
    if cue:return [dict(role="system",content=game["features"]["goal_line_clearance"]["system"]),dict(role="user",content=cue)]
