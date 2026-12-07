"""Ask Inkling to reconsider only a pass it has actually chosen that trips the learned offside warning."""
from offside_attempt import briefing as warning
from onside_passing import POWER

def warning_for_choice(game,i):
    proposed=game["decisions"][i].get("proposed_reply")
    if proposed not in POWER:return None
    fs=game["features"].copy();cfg=fs.pop("pass_review")
    if proposed=="p" and "short_cut" in cfg:
        cfg=dict(cfg,cut=cfg["short_cut"])
    maybe=warning(dict(game,features=dict(fs,offside_attempt=cfg)),i)
    if maybe is None or proposed in maybe[2]:return None
    return maybe[0],proposed,maybe[2]

def followup(game,i):
    if game["features"]["pass_review"].get("finish_route"):
        from reviewed_delivery import continuation
        return continuation(game,i)

def briefing(game,i):
    next_step=followup(game,i)
    if next_step:
        from player_context import messages_at
        from phase_controls import keys_for,options
        from sampling_protocol import displayed_keys
        fs=game["features"].copy();fs.pop("pass_review")
        ordinary=messages_at(dict(game,features=fs),i)[1]["content"]
        keys=displayed_keys(ordinary,keys_for(*options(fs)))
        usual=ordinary.split("preference is ",1)[1][0] if "preference is " in ordinary else next(iter(keys))
        return next_step[0],usual,next_step[1]
    return warning_for_choice(game,i)

def messages(game,i):
    cue=briefing(game,i)
    if cue:return [dict(role="system",content=game["features"]["pass_review"]["system"]),dict(role="user",content=cue[0])]

def decide(game,i,choose):
    from player_context import messages_at
    first=messages_at(game,i)
    proposed=choose(first)
    if first[0]["content"]==game["features"]["pass_review"]["system"] and followup(game,i):
        return proposed
    if proposed in POWER:
        game["decisions"][i]["proposed_reply"]=proposed
        second=messages(game,i)
        if second:return choose(second)
    if "pass_aim_change" in game["features"]:
        from pass_aim_change import SYSTEM, reconsider
        cue = reconsider(game["decisions"], i, proposed, game["features"]["pass_aim_change"].get("agreement",False))
        if cue:
            game["decisions"][i]["steering_reply"] = proposed
            return choose([dict(role="system",content=SYSTEM),dict(role="user",content=cue[0])])
    return proposed
