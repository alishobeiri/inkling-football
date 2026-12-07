"""Expose native shot-button duration as consecutive single-key decisions."""
from math import hypot

from decision_timing import horizon
from tactical_context import xy


def opening(s, cfg):
    n = s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n] or s["ball"][0]<=.48:
        return False
    if "rule" in cfg:
        from shooting_window import geometry
        rule = cfg["rule"]
        return (geometry(s)[rule["field"]] <= rule["threshold"]) == rule["below"]
    return True


def held_ticks(game, index, cfg):
    rows = game["decisions"]
    s = rows[index]["state"]
    if not s["active"] or s["mode"]!="normal" or s["possession"][0]==1:
        return 0
    if s["possession"]!=[0,s["active"]]:
        bx,by = xy(s["ball"])
        x,y = xy(s["ours"][s["active"]])
        if s["possession"][0]!=-1 or hypot(x-bx,y-by)>.07 or s["ball"][2]>1.6:
            return 0
    frame = rows[index]["frame"]
    count = 0
    for prior in reversed(rows[max(0,index-8):index]):
        if (prior.get("reply")!="s" or frame-prior["frame"] != count+1 or
                prior["state"]["active"]!=s["active"] or prior["state"]["score"]!=s["score"]):
            break
        count += 1
    return count if count and opening(rows[index-count]["state"],cfg) else 0


def match_horizon(game,index,action,nominal,timing):
    s = game["decisions"][index]["state"]
    scout=game.get("features",{}).get("demonstration_scout")
    if scout:
        from demonstration_scout import eligible
        if eligible(s,scout.get("scope","all")):
            return 1
    cfg = game.get("features",{}).get("shot_button")
    if cfg and action=="shot" and (opening(s,cfg) or held_ticks(game,index,cfg)):
        return 1
    return horizon(s,action,nominal,timing)


def messages(game,index):
    from player_context import messages_at
    features = game["features"].copy()
    cfg = features.pop("shot_button")
    base = messages_at(dict(game,features=features),index)
    held = held_ticks(game,index,cfg)
    if not held:
        return base
    target = cfg["ticks"]
    progress = ("The shot is still charging for this distance." if held<target else
                "The shot has reached the planned power for this distance.")
    text = (f"@ has held shoot for {held} of the intended {target} ticks. {progress} "
            "s=hold the shot button one more tick | 5=release it now to strike")
    return [base[0],{"role":"user","content":text}]
