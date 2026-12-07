"""Help a defender decide whether to kick on a contested first touch in our half."""
from math import dist

from offside_attempt import initial_request
from pass_release_routes import route
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from player_pass_value import place
from regain_first_heading import exits
from sampling_protocol import DELIBERATION, MENU_SUFFIX
from shot_preparation import metres

SYSTEM = ("You control @. Our goal is left. On a contested regain, choose the first touch that "
          "best prevents a goal against and keeps a usable outlet. A pass needs time for foot contact. "
          "Check the challenger and the passing lane. " + DELIBERATION + MENU_SUFFIX)
PASSES = ("p","h","l")


def opening(rows,i,key,mode):
    if key not in PASSES:
        return
    s = rows[i]["state"]
    n = s["active"]
    if not n or s["mode"]!="normal" or s["ball"][0]>=0 or s["possession"]!=[0,n] or s["ball"][2]>1.25:
        return
    if not initial_request(rows,i):
        return
    # This is the first controlled touch, or one of its next two simulation ticks.
    last_rival = None
    for j in range(i-1,max(-1,i-22),-1):
        prev = rows[j]["state"]
        if prev["mode"]!="normal" or prev["score"]!=s["score"]:
            return
        team,owner = prev["possession"]
        if team==1:
            last_rival=owner
            break
        if team==0 and (owner!=n or i-j>=3):
            return
        if rows[j].get("target_comparison",{}).get("first_outlet"):
            return
    if last_rival is None:
        return
    me=metres(s["ours"][n])
    if dist(me,metres(s["ball"]))>2.5:
        return
    gap,marker=min((dist(me,metres(pos)),k) for k,(pos,on) in enumerate(zip(s["theirs"],s["theirs_active"])) if on)
    if gap>1.5:
        return
    escape,_,space,outlets=exits(s)
    if not escape:
        return
    # Avoid facing into immediate contact for the sake of a good distant receiver.
    feasible=[k for k in outlets if space[k]>=max(1.5,space[escape]-1.25)]
    toward=max(feasible,key=lambda k:(min(7,outlets[k]["lane"])+min(8,outlets[k]["room"]),space[k])) if feasible else None
    move=toward if mode=="outlet" and toward else escape
    tag=dict(first_outlet="start",original=key,move=move,marker=marker)
    heading=held_key(s)
    now=route(s,heading,key) if heading else None
    text=(f"@ #{n} ({place(s,n)}) has just won the ball. Their #{marker} is {gap:.1f} m away. ")
    if now:
        text+=(f"The {KEY_TO_ACTION[key].replace('_',' ')} is likely aimed at #{now['shirt']} ({now['role']}), "
               f"with {now['lane']:.1f} m of projected clearance along the route. ")
        if now["offside"]:
            text+="There is offside risk. "
    kick=f"{key}=try the {KEY_TO_ACTION[key].replace('_',' ')} now"
    turn=f"{move}=turn {KEY_TO_ACTION[move].replace('_',' ')} into {space[move]:.1f} m of projected room"
    if toward and mode=="outlet":
        p=outlets[toward]
        tag["target"]=p["shirt"]
        turn+=f", facing a ground outlet to #{p['shirt']} ({p['role']})"
    options=(kick,turn) if (s["steps_left"]+n)%2 else (turn,kick)
    return text+" | ".join(options),tag


def choice(rows,i,key,mode):
    s=rows[i]["state"]
    if i and mode=="outlet":
        prev=rows[i-1]
        tag=prev.get("target_comparison",{})
        if ("target" in tag and tag.get("first_outlet")=="start" and prev["reply"]==tag["move"] and key!="p"
                and s["mode"]=="normal" and s["score"]==prev["state"]["score"] and s["active"]==prev["state"]["active"]
                and s["possession"]==[0,s["active"]] and held_key(s)==tag["move"]):
            p=route(s,tag["move"],"p")
            if p and p["shirt"]==tag["target"] and not p["offside"] and p["lane"]>=1.5 and p["room"]>=2.5:
                return (f"@ turned toward #{p['shirt']}. Projected lane clearance {p['lane']:.1f} m. "
                        f"p=play the short pass | {key}={KEY_TO_ACTION.get(key,key).replace('_',' ')}",
                        dict(first_outlet="follow",original=key,target=p["shirt"]))
    return opening(rows,i,key,mode)
