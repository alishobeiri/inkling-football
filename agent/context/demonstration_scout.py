"""Present feasible buttons estimated from earlier demonstrations and the current visible situation."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from action_availability import ranked_scores

from demonstration_context import measurements
from player_context import ACTION_KEYS, KEY_TO_ACTION

ROOT = Path(__file__).resolve().parent
SCOUT_RULES = ("The two buttons come from an estimate fitted to a strong player's previous games. "
               "Read the current phase. Use the preferred button when it fits the play, or choose the alternative.")


def eligible(s,scope):
    if scope=="all":
        return True
    if s["mode"]!="normal":
        return False
    if scope=="carrier":
        return s["active"]!=0 and s["possession"]==[0,s["active"]]
    if scope=="attack":
        return s["ball"][0]>0 and s["possession"][0]!=1
    if scope=="defense":
        return s["possession"][0]!=0 and s["ball"][0]<0
    raise ValueError(f"Unknown demonstration scope {scope}")


@lru_cache(maxsize=4)
def weights(path, signature):
    source=(ROOT/path).resolve()
    if sha256(source.read_bytes()).hexdigest()!=signature:
        raise ValueError("The frozen demonstration estimates have changed")
    with np.load(source,allow_pickle=False) as archive:
        return {k:archive[k] for k in archive.files}


def scores(facts, params):
    x=np.fromiter(facts.values(),dtype=np.float32,count=len(facts))
    z=np.clip((x-params["mean"])/params["scale"],-8,8)
    for i in range(3):
        z=np.maximum(z@params[f"w{i}"]+params[f"b{i}"],0)
    return z@params["w3"]+params["b3"]


def messages(game,index):
    rows=game["decisions"]
    s=rows[index]["state"]
    cfg=game["features"]["demonstration_scout"]
    scope=cfg.get("scope","all")
    if not eligible(s,scope):
        from player_context import messages_at
        features=game["features"].copy()
        del features["demonstration_scout"]
        return messages_at(dict(game,features=features),index)
    params=weights(cfg["path"],cfg["sha256"])
    logits=scores(measurements(s,rows[max(0,index-4):index]),params)
    logits=ranked_scores(s,logits,game["features"].get("action_availability"))
    top=np.argsort(-logits)[:2]
    first,second=[ACTION_KEYS[i] for i in top]
    phase=("restart" if s["mode"]!="normal" else "our carrier" if s["possession"]==[0,s["active"]] else
           "their carrier" if s["possession"][0]==1 else "loose ball" if s["possession"][0]==-1 else "support")
    strength="clear" if logits[top[0]]-logits[top[1]]>1 else "slight"
    text=(f"Phase {phase}. From past demonstrations, the {strength} preference is "
          f"{first}={KEY_TO_ACTION[first].replace('_',' ')}. Alternative {second}={KEY_TO_ACTION[second].replace('_',' ')}.")
    system=game["system_prompt"]+("\n"+SCOUT_RULES if scope!="all" else "")
    return [{"role":"system","content":system},{"role":"user","content":text}]
