"""Describe how defenders moved in similar turnovers from hard-match replays."""
from collections import Counter
from functools import lru_cache
from math import dist

import numpy as np

from passing_targets import held_key
from player_context import KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT
from shot_preparation import metres

SYSTEM = ("You control @ and defend the left goal. The opponent just won the ball. "
          "Use the ball carrier's run, your momentum, and your covering teammates to decide whether to "
          "close immediately or recover inside. The past plays are examples. Choose one displayed button." + MENU_SUFFIX)
MIRROR = {"9":"3","3":"9","2":"8","8":"2","1":"7","7":"1","4":"4","6":"6"}


def transition(rows, i):
    s = rows[i]["state"]
    side,owner = s["possession"]
    if side != 1 or owner < 1 or not s["active"] or s["mode"] != "normal" or s["ball"][0] >= 0:
        return
    began = i
    for j in range(i-1,max(-1,i-28),-1):
        z = rows[j]["state"]
        if z["score"] != s["score"] or z["mode"] != "normal":
            return
        if z["possession"][0] == 0:
            if i-began <= 10:
                return began
            return
        if z["possession"][0] == 1:
            began=j
            if i-began>10:
                return


def geometry(state, age):
    n=state["active"]
    rival=state["possession"][1]
    carrier=np.array(metres(state["theirs"][rival]))
    me=np.array(metres(state["ours"][n]))
    runner=np.array(metres(state["theirs_direction"][rival]))
    motion=np.array(metres(state["ours_direction"][n]))
    flip=carrier[1] < 0
    sy=-1 if flip else 1
    relative=me-carrier
    mates=[np.array(metres(p)) for j,(p,on) in enumerate(zip(state["ours"],state["ours_active"])) if on and j not in (0,n)]
    closest=min(dist(carrier,p) for p in mates)
    cover=sum(p[0]<carrier[0] and abs(p[1]-carrier[1])<15 for p in mates)
    x=[relative[0]/3,relative[1]*sy/3,motion[0]/.32,motion[1]*sy/.32,
       runner[0]/.32,runner[1]*sy/.32,(carrier[0]+54.4)/14,abs(carrier[1])/10,
       min(16,closest)/6,min(3,cover)/1.5,age/8]
    return x,flip,(carrier,me,runner,motion,closest,cover)


@lru_cache(maxsize=4)
def decode(serialized):
    import json
    records=json.loads(serialized)
    return records,np.array([r["x"] for r in records])


def examples(state,age,cfg):
    x,flip,detail=geometry(state,age)
    records,matrix=decode(cfg["examples"])
    distances=np.sum((matrix-x)**2, axis=1)
    near=[]
    seen=set()
    for j in np.argsort(distances):
        r=records[j]
        if r["spell"] in seen:
            continue
        near.append(r)
        seen.add(r["spell"])
        if len(near)==9:
            break
    votes=Counter(r["key"] for r in near)
    best,count=votes.most_common(1)[0]
    if count<4:
        return
    aligned=[r for r in near if np.dot(UNIT[r["key"]],UNIT[best])>.65]
    if len(aligned)<6:
        return
    key=MIRROR[best] if flip else best
    return key,aligned,detail


def offer(rows,i,key,cfg,previous=None):
    if key not in UNIT and key not in ("5","r"):
        return
    began=transition(rows,i)
    if began is None:
        return
    s=rows[i]["state"]
    if previous:
        if began!=previous["spell"] or i-previous["launch"]>6 or s["active"]!=previous["shirt"]:
            return
    elif i!=began:
        return
    prediction=examples(s,i-began,cfg)
    if not prediction:
        return
    alt,near,(carrier,me,runner,motion,closest,cover)=prediction
    held=held_key(s)
    if alt==key or (key in ("5","r") and alt==held):
        return
    if dist(carrier,me)>16:
        return
    def describe(button):
        head=button if button in UNIT else held
        title=KEY_TO_ACTION[button].replace("_"," ")
        if not head:
            return f"{button}={title}"
        predicted=me+motion+2.2*np.asarray(UNIT[head])
        rival=carrier+4*runner
        return f"{button}={title}, projected gap {dist(predicted,rival):.1f} m, {rival[0]-predicted[0]:+.1f} m goal-side"
    menu=[describe(key),describe(alt)]
    if (s["steps_left"]+s["active"])%2:
        menu.reverse()
    own=sum(r["recovery"] for r in near)
    text=(f"@ #{s['active']} is {dist(carrier,me):.1f} m from their #{s['possession'][1]}, {carrier[0]-me[0]:+.1f} m goal-side. "
          f"Our nearest other defender is {closest:.1f} m from the carrier; {cover} other outfielders cover inside. "
          f"In {len(near)} of nine similar hard-opponent turnovers the reference defender moved approximately "
          f"{KEY_TO_ACTION[alt].replace('_',' ')}. In {own} of those plays his team won the ball within 3 s. "
          "Positive goal-side distance puts @ nearer our goal line. "+ " | ".join(menu))
    return text,dict(original=key,options=[key,alt],alternative=alt,spell=began,
                     launch=previous["launch"] if previous else i,shirt=s["active"])


def consider(rows,i,key,cfg):
    prior=rows[i-1] if i else {}
    saved=prior.get("recovery_example")
    if saved and prior["reply"]!=saved["original"]:
        continued=offer(rows,i,key,cfg,saved)
        if continued:
            return continued
    return offer(rows,i,key,cfg)


def instruction(cfg,tag,index):
    return cfg.get("initial_instruction",SYSTEM) if tag["launch"]==index else SYSTEM
