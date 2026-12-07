"""Trace an actual completed pass and the passer's continuing run into a return lane."""
from math import dist

from onside_passing import margin
from opponent_receiver import weights, probabilities
from passing_targets import held_key, receivers, receiver_on_heading
from player_context import KEY_TO_ACTION
from short_pass_receiver import encode
from tactical_context import KEYS, direction, lane_gap, xy

GUIDE = ("You control @ and attack right. After a teammate plays you the ball, watch whether they keep "
         "running into space. A short return can get them beyond their marker. Aim at the runner first "
         "if needed. Recheck the lane before passing. You can also keep the ball. Choose one listed key.")


def passer(rows,i):
    s = rows[i]["state"]
    n = s["active"]
    if not n or s["mode"] != "normal" or s["possession"] != [0,n]:
        return None
    arrived = i
    earlier = None
    for j in range(i-1,max(-1,i-38),-1):
        z = rows[j]["state"]
        if z["mode"] != "normal" or z["score"] != s["score"] or z["possession"][0] == 1:
            return None
        side, shirt = z["possession"]
        if side == 0 and shirt == n:
            if earlier is not None or rows[j].get("reply") in ("p","h","l","s"):
                return None
            arrived = j
            if i-arrived >= 9:
                return None
        elif side == 0:
            if earlier is not None and earlier != shirt:
                return None
            earlier = shirt
            if shirt and z["active"] == shirt and rows[j].get("reply") in ("p","l","h"):
                return shirt,j,arrived
    return None


def opportunity(rows,i):
    prev = passer(rows,i)
    if prev is None:
        return None
    shirt,launch,arrived = prev
    s = rows[i]["state"]
    if not -.50 < s["ball"][0] < .78 or not s["ours_active"][shirt] or margin(s,shirt) > -.5:
        return None
    mx,my,targets = receivers(s,rows[i-1]["state"])
    x,y = next((x,y) for n,x,y in targets if n == shirt)
    pos = xy(s["ours"][shirt])
    vx,_ = xy(s["ours_direction"][shirt])
    gain = (x-xy(rows[launch]["state"]["ours"][shirt])[0])*54.4
    length = dist((mx,my),(x,y))*54.4
    if gain < 1.8 or vx*54.4 < .10 or not 4.5 <= length <= 28 or x < mx-.09:
        return None
    rivals = [xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    space = min(dist((x,y),p) for p in rivals)*54.4
    lane = lane_gap((mx,my),(x,y),rivals)*54.4
    if space < 3 or lane < 1.7:
        return None
    facing = held_key(s)
    ideal = direction((x,y),(mx,my))
    options = [k for k in KEYS if receiver_on_heading(mx,my,targets,k,.16)[0] == shirt]
    if not options:
        return None
    def angle(k):
        offset = abs(KEYS.index(k)-KEYS.index(ideal))
        return min(offset,8-offset)
    aim = facing if facing in options and angle(facing) <= 1 else min(options,key=angle)
    if angle(aim) > 1:
        return None
    return dict(passer=shirt,launch=launch,arrival=arrived,head=aim,button="p" if aim == facing else aim,
                space=space,lane=lane,gain=gain,forward=(pos[0]-mx)*54.4,
                pressure=min(dist((mx,my),p) for p in rivals)*54.4)


def briefing(game,i):
    from player_context import messages_at
    rows = game["decisions"]
    cue = opportunity(rows,i)
    if cue is None:
        return None
    cfg = game["features"]["return_run"]
    if cfg["approach"] == "under_pressure" and cue["pressure"] > 5:
        return None
    key = cue["button"]
    if key == "p":
        x,mask,_ = encode(rows,i)
        p = probabilities(x,mask,weights(cfg["path"],cfg["sha256"]))
        if p[cue["passer"]] < .48 or int(p.argmax()) != cue["passer"]:
            return None
    features = game["features"].copy()
    del features["return_run"]
    parent = messages_at(dict(game,features=features),i)[-1]["content"]
    if "preference is " not in parent:
        return None
    original = parent.split("preference is ")[1][0]
    if original in ("s",key):
        return None
    name = KEY_TO_ACTION[key].replace("_"," ")
    call = "play the short return now" if key == "p" else f"aim {name} for the return pass"
    text = (f"The player who passed to @ is still running forward into an open lane. "
            f"{original}={KEY_TO_ACTION[original].replace('_',' ')} | {key}={call}")
    return text, (original,key), cue


def messages(game,i):
    cue = briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["return_run"]["system"]),dict(role="user",content=cue[0])]
