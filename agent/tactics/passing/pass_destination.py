"""Estimate who gets the next touch after a short, long or lofted pass."""
import numpy as np
import re
from math import dist

from onside_passing import POWER
from opponent_receiver import probabilities
from short_pass_receiver import NO_COMPLETION, encode
from tactical_context import xy

GUIDE = ("You control @. Judge the pass by who can actually receive it, where that leaves the attack and "
         "whether a lost ball exposes our goal. A cross to a runner in the box can be worth attempting. "
         "Choose one displayed button.")


def features(rows, index, key):
    runners, available, nominal = encode(rows, index, POWER[key])
    buttons = np.broadcast_to([float(k == key) for k in POWER], (len(runners), len(POWER)))
    return np.concatenate((runners, buttons), axis=1, dtype=np.float32), available, nominal


def forecast(rows, index, key, model):
    x, available, nominal = features(rows, index, key)
    chances = probabilities(x, available, model)
    team = chances[:NO_COMPLETION]
    shirt = int(team.argmax())
    return shirt, float(team[shirt]), float(team.sum()), nominal


def briefing(game, index):
    from opponent_receiver import weights
    from pass_counter_risk import pass_facts, predictions, ready
    from player_context import KEY_TO_ACTION, messages_at
    rows = game["decisions"]
    if not ready(rows,index):
        return None
    fs = game["features"].copy()
    cfg = fs.pop("pass_destination")
    ordinary = messages_at(dict(game,features=fs),index)[1]["content"]
    keys = re.findall(r"(?:^|\s)([^\s=]+)=", ordinary)
    if len(keys)!=2 or keys[0]==keys[1] or any(k not in POWER for k in keys):
        return None
    model = weights(cfg["path"],cfg["sha256"])
    outcomes = {k:forecast(rows,index,k,model) for k in keys}
    if not any(p>=.5 and shirt!=nominal for shirt,p,_,nominal in outcomes.values()):
        return None
    s = rows[index]["state"]
    counter = cfg["counter"]
    risk_model = weights(counter["path"],counter["sha256"])
    risks = {k:predictions(pass_facts(rows,index,k)[0],risk_model) for k in keys}
    if max(r[1] for r in risks.values())<counter["threshold"]:
        return None
    start = xy(s["ours"][s["active"]])
    rivals = [xy(pos) for pos,on in zip(s["theirs"],s["theirs_active"]) if on]
    descriptions = []
    for k in keys:
        shirt, confidence, completion, _ = outcomes[k]
        if confidence>=.5:
            end = xy(s["ours"][shirt])
            advance = (end[0]-start[0])*54.4
            location = ("in their box" if end[0]*54.4>=37.9 and abs(end[1])*54.4<=20.16 else
                        "ahead" if advance>3 else "behind" if advance< -3 else "level")
            pressure = "closely marked" if min(dist(end,opp) for opp in rivals)*54.4<3.5 else "has space"
            target = f"likely #{shirt} {location}, {pressure}"
        else:
            target = "receiver uncertain"
        receipt = "good" if completion>=.6 else "poor" if completion<.4 else "mixed"
        _, danger, attack = risks[k]
        risk = "exposes our box" if danger>=counter["threshold"] else "lower counter risk"
        upside = ", chance in their box" if attack>=.18 else ""
        descriptions.append(f"{k}={KEY_TO_ACTION[k].replace('_',' ')}, {target}, {receipt} completion chance, {risk}{upside}")
    return " | ".join(descriptions), tuple(keys), dict(named=sum(p>=.5 for _,p,_,_ in outcomes.values()))


def messages(game,index):
    cue = briefing(game,index)
    if cue:
        return [dict(role="system",content=game["features"]["pass_destination"]["system"]),dict(role="user",content=cue[0])]
