"""Combine action estimates from the original and touchline-reflected views of a situation."""
from functools import lru_cache
import numpy as np
from demonstration_context import measurements
from demonstration_scout import scores, weights
from player_context import ACTION_KEYS, KEY_TO_ACTION

REFLECT = {"1":"7","2":"8","3":"9","7":"1","8":"2","9":"3"}
REMAP = np.asarray([ACTION_KEYS.index(REFLECT.get(k,k)) for k in ACTION_KEYS])


@lru_cache(maxsize=4)
def reflection(fields):
    take, sign = [], []
    for k in fields:
        opposite = "direction held "+REFLECT.get(k[-1], k[-1]) if k.startswith("direction held ") else k
        take.append(fields.index(opposite))
        sign.append(-1 if "below" in k or "downward" in k else 1)
    return np.asarray(take), np.asarray(sign, dtype=np.float32)


def messages(game, index):
    rows = game["decisions"]
    s = rows[index]["state"]
    cfg = game["features"]["mirrored_scout"]
    info = game["features"]["demonstration_scout"]
    model = weights(info["path"],info["sha256"])
    f = measurements(s,rows[max(0,index-4):index])
    ordinary = scores(f,model)
    phase = ("restart" if s["mode"]!="normal" else "our carrier" if s["possession"]==[0,s["active"]]
             else "their carrier" if s["possession"][0]==1 else "loose ball" if s["possession"][0]==-1 else "support")
    defending = s["mode"]=="normal" and s["possession"][0]!=0 and s["ball"][0]<.1
    field_group = cfg["scope"]
    ranks = ordinary
    if field_group=="all" or field_group=="defense" and defending or field_group=="possession" and phase=="our carrier":
        take, sign = reflection(tuple(f))
        mixed = np.fromiter(f.values(),dtype=np.float32)[take]*sign
        mirrored = scores(dict(zip(f,mixed)),model)[REMAP]
        ranks = ordinary+cfg["weight"]*(mirrored-ordinary)
    a,b = np.argsort(-ranks)[:2]
    first,second = ACTION_KEYS[a],ACTION_KEYS[b]
    strength = "clear" if ranks[a]-ranks[b]>1 else "slight"
    text = (f"Phase {phase}. From past demonstrations, the {strength} preference is "
            f"{first}={KEY_TO_ACTION[first].replace('_',' ')}. Alternative {second}={KEY_TO_ACTION[second].replace('_',' ')}.")
    return [dict(role="system",content=game["system_prompt"]),dict(role="user",content=text)]
