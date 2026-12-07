"""Offer a return pass to the original passer once they have made a run ahead of the ball."""
import re

from onside_passing import margin
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from return_run import opportunity

GUIDE=("You control @ and attack right. A teammate who passed to you has run ahead into a return lane. "
       "You can play a one-two. Set your direction, press short pass, and keep the pass aimed until it leaves "
       "your foot. Reassess at every step. Keep the ordinary play when the runner's route closes.")


def briefing(game,i):
    from player_context import messages_at
    rows=game["decisions"]
    s=rows[i]["state"]
    if s["mode"]!="normal" or not s["active"] or s["possession"]!=[0,s["active"]]:
        return None
    start=i
    while start>0 and i-start<17:
        old=rows[start-1]["state"]
        if old["possession"]!=s["possession"] or old["active"]!=s["active"] or old["score"]!=s["score"] or old["mode"]!="normal":
            break
        start-=1
    if i-start>=17:
        return None
    for j in range(start,i+1):
        cue=opportunity(rows,j)
        if cue:
            break
    else:
        return None
    if cue["forward"]<0 or not s["ours_active"][cue["passer"]]:
        return None
    head=cue["head"]
    initial=cue["button"]
    fire=j+int(initial!="p")
    if i>j and rows[j].get("reply")!=initial:
        return None
    if i<=fire:
        if margin(s,cue["passer"])>-.5:
            return None
        proposed=head if i==j and initial!="p" else "p"
        phase="aim" if proposed!="p" else "pass"
    else:
        if i>fire+7 or rows[fire].get("reply")!="p":
            return None
        for t in range(fire+1,i):
            prior="5" if held_key(rows[t]["state"])==head else head
            if rows[t].get("reply")!=prior:
                return None
        proposed="5" if held_key(s)==head else head
        phase="follow"
    parent=game["features"].copy()
    del parent["return_combination"]
    old=messages_at(dict(game,features=parent),i)[-1]["content"]
    normal=[k for k in re.findall(r"(?:^|\s)([^\s=]+)=",old) if k in KEY_TO_ACTION and k!=proposed]
    if not normal:
        return None
    usual=normal[0]
    runner=cue["passer"]
    call={"aim":f"aim {KEY_TO_ACTION[head].replace('_',' ')} at the runner",
          "pass":f"pass short to #{runner} now",
          "follow":f"keep the return aimed at #{runner}"}[phase]
    status=(f"@ received the ball from #{runner}, who has run ahead into space." if phase=="aim" else
            f"#{runner} played the first pass and is ahead. The return lane is onside." if phase=="pass" else
            f"The short pass is queued and @ still has the ball. #{runner} is the intended runner.")
    text=f"{status} {proposed}={call} | {usual}={KEY_TO_ACTION[usual].replace('_',' ')}"
    return text,(usual,proposed),dict(cue,button=proposed,phase=phase)


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["return_combination"]["system"]),dict(role="user",content=cue[0])]
