"""Describe a first touch with space after a completed backward short pass."""
from math import dist

from phase_controls import keys_for, options, prompt_keys
from possession_routes import carry_clearance, rival_positions
from sampling_protocol import MENU_SUFFIX, displayed_keys
from tactical_context import KEYS, xy
from turnover_steps import VECTORS

SYSTEM = ("You are the player marked @. Your team attacks right. You have just received a pass back. "
          "Use the first touch to keep the ball away from the nearest challenger when there is space. "
          "If an immediate pass or a shot is better, you can play it now. Choose one displayed key." + MENU_SUFFIX)


def receive_button(s, mode):
    n = s["active"]
    if not n or s["possession"] != [0,n]:
        return None
    if mode == "settle":
        return "R" if "sprint" in s["sticky"] else None
    if mode != "move":
        raise ValueError(mode)
    me = xy(s["ours"][n])
    worlds = rival_positions(s)
    marker = min(worlds[0], key=lambda q:dist(q,me))
    if dist(marker,me)*54.4 > 7:
        return None
    scores = []
    for key in KEYS:
        u,v = VECTORS[key]
        end = (me[0]+4*u/54.4,me[1]+4*v/54.4)
        if end[0] < -.75 and abs(end[1])*54.4 < 14 and u < 0:
            continue
        clearance = carry_clearance(me,key,worlds,4)
        if clearance >= 2 and dist(end,marker) > dist(me,marker):
            scores.append((clearance+.4*u,key))
    return max(scores)[1] if scores else None


def incoming(rows, index):
    s = rows[index]["state"]
    n = s["active"]
    if (not index or not n or s["mode"] != "normal" or s["possession"] != [0,n]
            or rows[index-1]["state"]["possession"] == [0,n]):
        return None
    passer = None
    for row in reversed(rows[max(0,index-40):index]):
        z = row["state"]
        side, owner = z["possession"]
        if z["mode"] != "normal" or z["score"] != s["score"] or side == 1:
            return None
        if side < 0:
            if passer is not None:
                return None
            continue
        if owner == n or (passer is not None and owner != passer):
            return None
        passer = owner
        if row.get("reply") in ("p","l","h","s"):
            if row["reply"] == "p" and z["active"] == passer and (z["ball"][0]-s["ball"][0])*54.4 >= 3:
                return passer
            return None


def briefing(game, index):
    from player_context import messages_at
    rows = game["decisions"]
    passer = incoming(rows,index)
    if passer is None:
        return None
    fs = game["features"].copy()
    cfg = fs.pop("return_first_touch")
    s = rows[index]["state"]
    key = receive_button(s,cfg["mode"])
    if key is None:
        return None
    normal = messages_at(dict(game,features=fs),index)[-1]["content"]
    labels = displayed_keys(normal,keys_for(*options(fs)))
    usual = normal.split("preference is ",1)[1][0] if "preference is " in normal else next(iter(labels))
    if set(labels) == {key}:
        return None
    labels = {k:action.replace("_"," ") for k,action in labels.items()}
    labels[key] = "take the first touch away from the nearest marker"
    assert set(labels) <= prompt_keys(cfg["system"]).keys()
    message = (f"@ received a short pass back from #{passer}. A marker is within seven metres. "
               + " | ".join(f"{k}={label}" for k,label in sorted(labels.items())))
    return message,usual,tuple(labels)


def messages(game,index):
    cue = briefing(game,index)
    if cue:
        return [dict(role="system",content=game["features"]["return_first_touch"]["system"]),
                dict(role="user",content=cue[0])]
