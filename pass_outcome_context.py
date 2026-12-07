"""Offer Inkling a forecast for a specific kick and a chance to set its direction on the next tick."""
from threading import local
from demonstration_context import measurements
from demonstration_scout import scores,weights
from passing_lanes import options,select
from player_context import ACTION_KEYS,KEY_TO_ACTION

_memory=local()


def opportunity(rows,index):
    # Cache the deterministic selection of nonoverlapping windows. An archived match can
    # also be inspected out of order; fill windows from the beginning on its first access.
    if getattr(_memory,"rows",None) is not rows:
        _memory.rows=rows
        _memory.scanned=-1
        _memory.last=-150
        _memory.events={}
    for i in range(_memory.scanned+1,index+1):
        row=rows[i];tick=row["frame"]
        if tick-_memory.last<150 or row["state"]["steps_left"]<=150:
            continue
        plans=options(row["state"])
        if len(plans)>=2:
            _memory.events[i]=plans
            _memory.last=tick
    _memory.scanned=max(index,_memory.scanned)
    return _memory.events.get(index)


def messages(game,index):
    rows=game["decisions"];s=rows[index]["state"]
    cfg=game["features"]["pass_outcomes"]
    plans=opportunity(rows,index)
    follow=False
    if plans is None and index:
        prior=rows[index-1]
        if (prior.get("reply") in ("p","l","h") and s["active"]==prior["state"]["active"]
                and s["mode"]=="normal" and s["score"]==prior["state"]["score"] and s["possession"][0]!=1):
            plans=opportunity(rows,index-1);follow=True
    if not plans:
        return None
    choice=select(plans,weights(cfg["path"],cfg["sha256"]),cfg["completion"],cfg["risk"])
    if choice is None:
        return None
    plan,receipt,deep=choice;k=plan["kick"]
    if follow and rows[index-1]["reply"]!=k:
        return None
    base=game["features"]["demonstration_scout"]
    rank=scores(measurements(s,rows[max(0,index-4):index]),weights(base["path"],base["sha256"]))
    proposed=plan["aim"] if follow else k
    usual=next(ACTION_KEYS[a] for a in rank.argsort()[::-1] if ACTION_KEYS[a]!=proposed)
    aim=KEY_TO_ACTION[plan["aim"]].replace("_"," ")
    opts={usual:KEY_TO_ACTION[usual].replace("_"," ")}
    if follow:
        text=f"@ just pressed {KEY_TO_ACTION[k].replace('_',' ')}. The intended teammate is {aim}. "
        opts[proposed]="aim the pass toward that teammate"
    else:
        f=plan["facts"]
        angle="forward" if f["progress"]>4 else "backward" if f["progress"]< -4 else "square"
        danger="below 5%" if deep<.05 else "5–15%" if deep<.15 else "15–25%" if deep<.25 else "at least 25%"
        text=(f"@ has the ball under pressure. A teammate is {aim} for a {angle} pass. "
              f"For this kick and aim, the estimated chance a teammate next controls the ball is about {round(float(receipt)*10)*10}%. "
              f"The chance an opponent has the ball deep in our half within six seconds is {danger}. ")
        opts[k]=f"start the {KEY_TO_ACTION[k].replace('_',' ')}"
    text+=" | ".join(f"{k}={opts[k]}" for k in ACTION_KEYS if k in opts)
    return [dict(role="system",content=cfg["system"]),dict(role="user",content=text)]
