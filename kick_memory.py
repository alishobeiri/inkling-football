"""Read the present touch together with the field on which Inkling started its last kick."""
import numpy as np
from demonstration_context import measurements
from demonstration_scout import scores, weights
from player_context import ACTION_KEYS, KEY_TO_ACTION

KICKS = "plhs"
BEFORE = ("@ upfield from centre","@ below centre","distance from @ to ball","nearest defender distance",
          "goalward lane clearance","receiver ahead of @","receiver below @","receiver lane clearance",
          "ball forward speed","ball downward speed","keeper off line","distance to their goal",
          "@ forward speed","@ downward speed","our keeper off line","@ is goalkeeper")


def vector(now, before, usual, key_index, held_count, fields):
    # Accept a single touch or batches of recorded touches with the same field ordering.
    take = [fields.index(name) for name in BEFORE]
    keys = np.eye(len(KICKS), dtype=np.float32)[key_index]
    return np.concatenate((now,before[...,take],usual,keys,np.asarray(held_count,dtype=np.float32)[...,None]),axis=-1)


def corrected(x, usual, model):
    z = np.clip((x-model["mean"])/model["scale"],-8,8)
    for i in range(2):
        z = np.maximum(0,z@model[f"w{i}"]+model[f"b{i}"])
    return usual+z@model["w2"]+model["b2"]


def messages(game,index):
    if index<1:
        return None
    rows=game["decisions"]; s=rows[index]["state"]; old=rows[index-1]["state"]
    key=rows[index-1]["reply"]
    if (key not in KICKS or old["mode"]!="normal" or s["mode"]!="normal" or s["score"]!=old["score"]
            or old["possession"]!=[0,old["active"]] or s["possession"][0]==1):
        return None
    cfg=game["features"]["kick_memory"]
    current=measurements(s,rows[max(0,index-4):index])
    prior=measurements(old,rows[max(0,index-5):index-1])
    base=game["features"]["demonstration_scout"]
    usual=scores(current,weights(base["path"],base["sha256"]))
    count=1
    while count<4 and index-count-1>=0 and rows[index-count-1]["reply"]==key and rows[index-count-1]["state"]["score"]==s["score"]:
        count+=1
    x=vector(np.asarray(list(current.values()),dtype=np.float32),np.asarray(list(prior.values()),dtype=np.float32),
             usual,KICKS.index(key),count,list(current))
    learned=corrected(x,usual,weights(cfg["path"],cfg["sha256"]))
    ranks=usual+cfg["weight"]*(learned-usual)
    a,b=np.argsort(-ranks)[:2]
    first,second=ACTION_KEYS[a],ACTION_KEYS[b]
    who="you still have the ball" if s["possession"]==[0,s["active"]] else "your teammate has it" if s["possession"][0]==0 else "the ball is loose"
    timing="once" if count==1 else "twice" if count==2 else "at least three times"
    strength="clear" if ranks[a]-ranks[b]>1 else "slight"
    text=(f"Your last input was {KEY_TO_ACTION[key].replace('_',' ')}, pressed {timing}. Now {who}. "
          f"From the two consecutive field observations, the {strength} preference is {first}={KEY_TO_ACTION[first].replace('_',' ')}. "
          f"Alternative {second}={KEY_TO_ACTION[second].replace('_',' ')}.")
    return [dict(role="system",content=cfg["system"]),dict(role="user",content=text)]
