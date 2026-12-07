"""Offer a ground pass while the runner is still onside at the projected kick contact."""
from math import dist
from moving_offside import projection
from offside_attempt import initial_request
from onside_passing import POWER, margin
from passing_targets import held_key, receivers, receiver_on_heading
from player_context import KEY_TO_ACTION
from protect_lead_pass import decide as usual_choice
from sampling_protocol import MENU_SUFFIX
from tactical_context import lane_gap, xy

SYSTEM = ("You control @ and attack right. Offside is judged at the teammate's touch that plays the ball. "
          "A runner can receive behind the defence if they are onside at that touch. Choose when to "
          "release the pass based on the moving line and the ground lane. Choose one displayed button." + MENU_SUFFIX)

CARRY = frozenset("123456789rRdDx")

def window(rows, i):
    s = rows[i]["state"]
    n = s["active"]
    if (i == 0 or not n or s["mode"] != "normal" or s["possession"] != [0,n]
            or s["ball"][0] < -.45 or s["ball"][0] > .74 or sum(s["theirs_active"]) < 2):
        return None
    prev = rows[i-1]["state"]
    head = held_key(s)
    if head not in ("3","6","9") or prev["possession"] != [0,n] or not initial_request(rows,i):
        return None
    pitch = receivers(s,prev)
    target, x, y = receiver_on_heading(*pitch,head,POWER["p"])
    if not target or s["ours"][target][0] <= 0 or x-pitch[0] < .075:
        return None
    start = margin(s,target)
    contact = projection(s,target,8)
    later = projection(s,target,18)
    if start > -1 or contact > -.65 or later < .2 or not 5 <= dist(pitch[:2],(x,y))*54.4 <= 29:
        return None
    opponents = [xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    free = min(dist((x,y),o) for o in opponents)*54.4
    lane = lane_gap(pitch[:2],(x,y),opponents)*54.4
    if free < 2.3 or lane < 1.45:
        return None
    return dict(target=target,head=head,contact=contact,later=later,lane=lane,free=free)

def cue(game,i,original):
    if original not in CARRY:
        return None
    rows = game["decisions"]
    if rows[i].get("proposed_reply") in POWER:
        return None
    f = window(rows,i)
    if f is None:
        return None
    n = rows[i]["state"]["active"]
    for prev in reversed(rows[max(0,i-12):i]):
        s = prev["state"]
        if s["possession"] != [0,n] or s["mode"] != "normal":
            break
        if prev.get("early_reply"):
            return None
    key_name = KEY_TO_ACTION[original].replace("_"," ")
    return (f"You are facing #{f['target']}. The ground lane is open. At the expected kick they are still "
            f"onside. Another second of running projects them beyond the line. "
            f"p=send the ground pass now | {original}=continue with {key_name}")

def messages(game,i):
    row = game["decisions"][i]
    if not row.get("early_reply"):
        return None
    line = cue(game,i,row["early_reply"])
    if line:
        return [dict(role="system",content=game["features"]["early_onside_pass"]["system"]),dict(role="user",content=line)]

def decide(game,i,choose):
    fs=game["features"].copy();fs.pop("early_onside_pass")
    original=usual_choice(dict(game,features=fs),i,choose)
    if cue(game,i,original) is None:
        return original
    game["decisions"][i]["early_reply"]=original
    return choose(messages(game,i))
