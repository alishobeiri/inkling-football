"""Separate easing off sprint from a dribble knock-on when contesting a first touch."""
from math import dist
from contested_outlet import first
from passing_targets import held_key
from protected_pass import turn
from sampling_protocol import MENU_SUFFIX
from tactical_context import xy

SYSTEM=("You control @ and defend the left goal. Sprint and dribble stay held. Together they push the "
        "ball farther ahead on a touch. Release sprint before a tight trap. Once the challenge is over, "
        "accelerate if space opens. Choose one displayed button."+MENU_SUFFIX)

def intervention(rows,i,mode):
    s=rows[i]["state"];n=s["active"]
    if n<=0 or s["mode"]!="normal" or s["ball"][0]>-.05:return None
    if first(rows,i) and "sprint" in s["sticky"]:
        return ("Both players can touch the ball. Sprint is held. R=release sprint for the first touch | "
                "5=keep sprinting through the contest",("R","5"))
    if mode=="ease" or not i:return None
    for j in range(i-1,max(-1,i-7),-1):
        old=rows[j]["state"]
        if old["active"]!=n or old["mode"]!="normal" or old["score"]!=s["score"]:break
        if rows[j].get("reply")!="R" or "sprint" not in old["sticky"] or not first(rows,j):continue
        age=i-j
        if s["possession"][0]==1 or dist(xy(s["ours"][n]),xy(s["ball"]))*54.4>3.3:return None
        if "sprint" in s["sticky"]:return None
        aim=turn(s) or held_key(s)
        if not aim:return None
        if mode=="turn":
            if age<=3:return f"Sprint is released. {aim}=steer away from the nearest challenger | 5=stay on this heading",(aim,"5")
            return None
        if mode!="trap":raise ValueError(mode)
        if age==1 and "dribble" not in s["sticky"]:
            return "Sprint is released. d=take a close dribbling touch | 5=let the ball settle",("d","5")
        if rows[j+1].get("reply")!="d" or "dribble" not in s["sticky"]:return None
        if age<=3:return f"Close dribble is on. {aim}=turn into space | 5=keep the current heading",(aim,"5")
        return "The first touch is over. D=release close dribble before accelerating | 5=keep close dribble",("D","5")
    return None

def messages(game,i):
    cfg=game["features"]["contact_speed"]
    cue=intervention(game["decisions"],i,cfg["mode"])
    if cue:return [dict(role="system",content=SYSTEM),dict(role="user",content=cue[0])]
