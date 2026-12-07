"""Offer a rare defensive alternative whose estimated benefit comes from match scores."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from danger_intervention import MOVES,situation
from player_context import KEY_TO_ACTION

GUIDE=("You defend the left goal. These options were compared in replays from the same football "
       "positions. Prefer the option with the better estimated scoring outcome when it fits this "
       "play. Only one player presses. After a switch check which shirt the game selected. "
       "Choose one native button.")
LABELS={"switch":"switch to the nearer presser","meet":"meet the next touch",
        "block":"block the shooting angle","challenge":"slide to challenge","brake":"stop the current run"}
COMPASS="63214789"


def option_features(facts,buttons,usual,key):
    index=COMPASS.find(key);before=COMPASS.find(usual)
    turn=abs(before-index) if min(index,before)>=0 else 4
    return [*facts,*(float(buttons.get(m)==key) for m in MOVES),
            key in COMPASS,usual in COMPASS,usual=="r",usual in ("5","x"),usual=="t",
            min(turn,8-turn),*(float(buttons.get(m)==usual) for m in MOVES)]


@lru_cache(maxsize=3)
def weights(path,signature):
    data=(Path(__file__).resolve().parent/path).read_bytes()
    if sha256(data).hexdigest()!=signature:raise ValueError("Changed defensive outcome model")
    return json.loads(data)


def value(x,m):
    total=m["bias"]
    for tree in m["trees"]:
        node=0
        while tree["left"][node]!=-1:
            node=(tree["left"] if x[tree["feature"][node]]<=tree["threshold"][node] else tree["right"])[node]
        total+=tree["value"][node]*m["rate"]
    return total


def recommend(facts,buttons,usual,model,cut):
    choices=[(value(option_features(facts,buttons,usual,k),model),k) for k in dict.fromkeys(buttons.values()) if k!=usual]
    if not choices:return None
    v,k=max(choices)
    return k if v>=cut else None


def messages(game,index):
    from concession_risk import messages as ordinary
    s=game["decisions"][index]["state"];cfg=game["features"]["danger_outcomes"]
    if s["steps_left"]%cfg["cadence"]!=0:return None
    event=situation(s)
    if event is None:return None
    facts,buttons=event;base=ordinary(game,index)
    usual=base[-1]["content"].split("preference is ")[1][0]
    k=recommend(facts,buttons,usual,weights(cfg["path"],cfg["sha256"]),cfg["cut"])
    if k is None:return base
    label=next(LABELS[m] for m in MOVES if buttons.get(m)==k)
    phase="Their carrier" if facts[3] else "A loose ball"
    lane="wide" if facts[1]>13 else "central"
    text=(f"{phase}, {lane} in our danger area. Matched replays favor {k}={label}. "
          f"Alternative {usual}={KEY_TO_ACTION[usual].replace('_',' ')}.")
    return [dict(role="system",content=cfg["system"]),dict(role="user",content=text)]
