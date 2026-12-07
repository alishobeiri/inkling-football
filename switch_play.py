"""Show the open flank to a crowded winger and check the intended receiver again before passing."""
from math import dist

from concession_risk import messages as ranked_messages
from onside_passing import margin
from passing_targets import held_key, receiver_on_heading, receivers
from player_context import ACTION_KEYS, KEY_TO_ACTION
from tactical_context import lane_gap, xy

GUIDE=("You control @ and attack right. When opponents surround the near flank, a switch of play can "
       "keep the ball and give a teammate room on the other side. A short inside pass can also move the "
       "ball away from pressure. Aim first if needed. Recheck the passing lane and offside line before "
       "striking. Choose one listed button.")


def passing_option(rows,i,mode,heading=None):
    s=rows[i]["state"]
    n=s["active"]
    if s["mode"]!="normal" or not n or s["possession"]!=[0,n] or not -.42<s["ball"][0]<.76:
        return None
    mx,my,targets=receivers(s,rows[i-1]["state"] if i else None)
    if abs(my)*54.4<13:
        return None
    opponents=[xy(p) for ind,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])) if ind and on]
    close=sorted(dist((mx,my),p)*54.4 for p in opponents)
    if not heading and (close[0]>7 or close[1]>13):
        return None
    side=1 if my>0 else -1
    headings=("7","8","9") if side>0 else ("1","2","3")
    current=held_key(s)
    candidates=[]
    for head in ((heading,) if heading else headings):
        if head not in headings:
            continue
        kick,power=("h",.44) if mode=="far" else ("p",.16)
        num,x,y=receiver_on_heading(mx,my,targets,head,power)
        if not num or margin(s,num)>-.6 or x<mx-.28:
            continue
        length=dist((mx,my),(x,y))*54.4
        width_gain=(my-y)*side*54.4
        room=min(dist((x,y),o) for o in opponents)*54.4
        if mode=="far":
            if y*side*54.4>2 or width_gain<18 or not 19<=length<=42 or room<6:
                continue
            # Check the destination of a loft and the first part of the path around the passer.
            first=(mx+(x-mx)*.23,my+(y-my)*.23)
            lane=54.4*lane_gap((mx,my),first,opponents)
            if lane<1.6:
                continue
        else:
            lane=54.4*lane_gap((mx,my),(x,y),opponents)
            if width_gain<6 or abs(y)>=abs(my)-.06 or not 6<=length<=24 or room<4 or lane<2.2:
                continue
        quality=.7*min(room,14)+.35*min(lane,7)+.13*width_gain+.23*(x-mx)*54.4+1.5*(head==current)
        candidates.append((quality,head,kick,num,room))
    return max(candidates) if candidates else None


def initial(game,i):
    mode=game["features"]["switch_play"]["mode"]
    rows=game["decisions"]
    option=passing_option(rows,i,mode)
    if option is None:
        return None
    base=ranked_messages(game,i)[1]["content"].split("preference is ")[1][0]
    if base=="s":
        return None
    _,head,kick,_,_=option
    proposal=kick if held_key(rows[i]["state"])==head else head
    if base==proposal:
        return None
    return base,proposal,option


def briefing(game,i):
    rows=game["decisions"]
    s=rows[i]["state"]
    if s["mode"]!="normal" or not s["active"] or s["possession"]!=[0,s["active"]]:
        return None
    mode=game["features"]["switch_play"]["mode"]
    head=held_key(s)
    if i and head and rows[i-1].get("reply")==head and s["possession"]==rows[i-1]["state"]["possession"]:
        prior=initial(game,i-1)
        if prior and prior[1]==head and held_key(rows[i-1]["state"])!=head:
            now=passing_option(rows,i,mode,head)
            if now and now[3]==prior[2][3]:
                _,_,kick,_,_=now
                purpose="loft across to the open flank" if mode=="far" else "play the short inside pass"
                return f"You have aimed across the pitch. Your teammate is still onside and open. 5=keep carrying | {kick}={purpose}",("5",kick)
    plan=initial(game,i)
    if plan is None:
        return None
    base,proposal,(_,head,kick,_,_)=plan
    desc="switch to the open flank with a loft" if mode=="far" else "pass inside to a free teammate"
    labels={base:KEY_TO_ACTION[base].replace("_"," "),proposal:desc if proposal==kick else
            "aim "+KEY_TO_ACTION[head].replace("_"," ")+" to "+desc}
    keys=tuple(k for k in ACTION_KEYS if k in labels)
    return "Two opponents are close on this flank. "+" | ".join(f"{k}={labels[k]}" for k in keys),keys


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["switch_play"]["system"]),
                dict(role="user",content=cue[0])]
