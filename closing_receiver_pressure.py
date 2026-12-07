"""Forecast how soon the closest defender can reach a receiver who slows on the ball."""
from math import dist

from receive_in_motion import choice as receiving_choice
from sampling_protocol import DELIBERATION,MENU_SUFFIX
from short_pass_projection import projected

NEUTRAL=("You control @ and attack the right goal. Choose the first button for a marked receiver. "
         "Consider the two routes and the time before pressure arrives. "+DELIBERATION+MENU_SUFFIX)
COACH=("You control @ and attack the right goal. Your coach dislikes seeing a receiver stay static while a "
       "marker closes. Take a moving first touch into available space, then look for the next pass. "
       "Play a first-time pass when it can leave safely before the challenge. "+DELIBERATION+MENU_SUFFIX)


def choice(rows,i,key):
    result=receiving_choice(rows,i,key,"turn")
    if not result:
        return
    s=rows[i]["state"]
    me=projected(s,"ours",s["active"],0)
    rivals=[n for n,on in enumerate(s["theirs_active"]) if on]
    # Compare the stationary receiver with the closest point on each defender's observed trajectory.
    gap,tick,marker=min((dist(me,projected(s,"theirs",n,t)),t,n) for n in rivals for t in range(1,7))
    now=dist(me,projected(s,"theirs",marker,0))
    if gap>2 or (gap>1 and now-gap<.3):
        return
    text,tag=result
    prefix=(f"If @ slows here, their #{marker} is on course to be {gap:.1f} m from this spot in {tick/10:.1f} s. ")
    return prefix+text,tag
