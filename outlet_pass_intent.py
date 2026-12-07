"""Carry the chosen receiving player's identity and heading between actual football decisions."""
from math import dist

from pass_release_routes import route
from passing_targets import held_key
from phase_controls import keys_for
from sampling_protocol import MENU_SUFFIX
from shot_preparation import metres
from tactical_context import KEYS

BUTTONS=keys_for(True,True,True)
SYSTEM=("You control @. Our goal is left. Choose whether to open a different ground passing lane by changing heading. "
        "A player with space still needs a clear route for the ball. Turning takes a touch and can let a defender tackle. "
        "Choose one displayed button."+MENU_SUFFIX)
SECOND=("You control @. You have turned toward a teammate. Reassess the lane and defender before releasing a ground pass. "
        "Choose one displayed button."+MENU_SUFFIX)
REMEMBER=("You control @. A short pass has been requested and the assisted receiver can still change until foot-to-ball "
          "contact. Keeping the original heading normally preserves your chosen teammate. If the route becomes dangerous "
          "you can change the next button. Choose one displayed button."+MENU_SUFFIX)


def label(key):
    return BUTTONS[key].replace("_"," ")


def opening(rows,t,key):
    row=rows[t];s=row["state"];n=s["active"]
    if s["score"][1] or s["mode"]!="normal" or s["possession"]!=[0,n] or not n or s["ball"][0]>=0:return
    if key not in ("h","l",*KEYS) or row.get("target_comparison"):return
    prev=rows[t-1]["state"] if t else s
    if prev["possession"]==[0,n] and prev["mode"]=="normal":return
    head=held_key(s)
    if not head:return
    direct=route(s,head,"p")
    if not direct or direct["lane"]>1.5:return
    offers=[]
    for k in KEYS:
        if k in (head,key):continue
        p=route(s,k,"p")
        if (not p or p["shirt"] in (0,direct["shirt"]) or p["offside"] or p["room"]<3.2 or
                p["lane"]<max(2.,direct["lane"]+1.5)):continue
        if dist(metres(s["ours"][n]),metres(s["ours"][p["shirt"]]))>28:continue
        value=min(8.,p["lane"])+.6*min(9.,p["room"])+.09*max(-18,min(16,p["gain"]))
        offers.append((value,k,p))
    if not offers:return
    _,k,p=max(offers,key=lambda r:(r[0],r[1]))
    pressure=min(dist(metres(s["ours"][n]),metres(q)) for q,on in zip(s["theirs"],s["theirs_active"]) if on)
    prompt=(f"@ #{n} has the ball in our half, opponent {pressure:.1f} m away. On current heading the ground "
            f"pass projects to #{direct['shirt']}, only {direct['lane']:.1f} m clearance along the lane. "
            f"Turning {label(k)} projects a different pass to #{p['shirt']} ({p['role']}), {p['gain']:+.0f} m upfield. "
            f"That lane has {p['lane']:.1f} m clearance; receiver has {p['room']:.1f} m on arrival. "
            f"{key}={label(key)} now | {k}=turn {label(k)} and reassess next touch")
    return dict(aim=k,receiver=p["shirt"],prompt=prompt)


def release_target(state, opening_state, aim, receiver):
    if (state["mode"]!="normal" or state["possession"]!=opening_state["possession"] or
            state["active"]!=opening_state["active"] or held_key(state)!=aim):
        return None
    target=route(state,aim,"p")
    if (target and target["shirt"]==receiver and not target["offside"] and
            target["room"]>=3.2 and target["lane"]>=2):
        return target


def release_text(state,target,key):
    return (f"@ #{state['active']} now faces #{target['shirt']}. Lane clearance "
            f"{target['lane']:.1f} m, projected receiver room {target['room']:.1f} m. "
            f"p=short pass on this heading | {key}={label(key)}")


def reminder_text(state,receiver,heading,age,key):
    n=state["active"]
    gap=min(dist(metres(state["ours"][n]),metres(p)) for p,on in zip(state["theirs"],state["theirs_active"]) if on)
    return (f"Pending ground pass from @ #{n} to #{receiver}. You pressed pass "
            f"{age*.1:.1f} s ago. You still control the ball. Nearest opponent {gap:.1f} m. "
            f"{heading}=keep the chosen {label(heading)} pass heading | {key}={label(key)} now")


def context(rows,i,key,remember):
    current=rows[i]["state"]
    for start in range(i-1,max(-1,i-9),-1):
        plan=rows[start].get("outlet_intent",{})
        if plan.get("stage")!="turn" or rows[start]["reply"]!=plan["move"]:
            continue
        initial=rows[start]["state"];aim=plan["move"];receiver=plan["receiver"]
        next_state=rows[start+1]["state"]
        target=release_target(next_state,initial,aim,receiver)
        tag=dict(receiver=receiver,original=key,aim=aim)
        if i==start+1 and target and key!="p":
            return SECOND,release_text(current,target,key),dict(tag,stage="release",move="p")
        if (i>start+1 and remember and target and rows[start+1]["reply"]=="p" and key!=aim and
                all(r["state"]["possession"]==initial["possession"] and r["state"]["active"]==initial["active"]
                    and r["state"]["mode"]=="normal" for r in rows[start+2:i+1]) and
                all(r["reply"]==aim for r in rows[start+2:i])):
            return REMEMBER,reminder_text(current,receiver,aim,i-start-1,key),dict(tag,stage="hold",move=aim)
        break
    offer=opening(rows,i,key)
    if offer:
        return SYSTEM,offer["prompt"],dict(stage="turn",receiver=offer["receiver"],original=key,move=offer["aim"],aim=offer["aim"])


def pair(system,text):
    return [dict(role="system",content=system),dict(role="user",content=text)]


def messages(game,i):
    rows=game["decisions"];tag=rows[i]["outlet_intent"]
    system,text,found=context(rows,i,tag["original"],game["features"]["outlet_pass_intent"]["remember_heading"])
    assert found==tag
    return pair(system,text)


def scoreless_build_out(rows, i, tag):
    """Choose the passing plan on the first blocked outlet, and end it at the opening goal."""
    state = rows[i]["state"]
    if state["score"] != [0, 0]:
        return False
    for previous in range(i-1, -1, -1):
        plan = rows[previous].get("outlet_style")
        if plan is not None:
            return plan["use"]
    if tag["stage"] != "turn":
        raise ValueError("The first build-out decision must identify a receiver")
    receiver = route(state, tag["aim"], "p")
    assert receiver and receiver["shirt"] == tag["receiver"]
    use = receiver["gain"] < 0
    rows[i]["outlet_style"] = dict(use=use, receiver=receiver["shirt"], gain=receiver["gain"])
    return use


def decide(game,i,choose):
    features=game["features"].copy();config=features.pop("outlet_pass_intent")
    if "contested_sprint" in features:
        from sprint_contested_touch import decide as original
    else:
        from passing_target_comparison import decide as original
    key=original(dict(game,features=features),i,choose)
    rows=game["decisions"];result=context(rows,i,key,config["remember_heading"])
    if not result:return key
    system,text,tag=result
    if config.get("scoreless_build_out") and not scoreless_build_out(rows, i, tag):
        return key
    rows[i]["outlet_intent"]=tag
    return choose(pair(system,text))

