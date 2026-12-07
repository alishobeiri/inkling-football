"""Change free-kick positioning only when the opponent is likely to get the first controlled touch."""
from math import exp

from restart_flight import launch
from restart_reception import SYSTEM as BASE,briefing as defend,observed
from sampling_protocol import MENU_SUFFIX

SYSTEM=(BASE.removesuffix(MENU_SUFFIX)+" The flight and the positions of both teams indicate their runner "
        "is likely to receive first. Get to the receiving point while the ball is in the air."+MENU_SUFFIX)


def briefing(game,i):
    rows=game["decisions"]
    start=launch(rows,i)
    if start is None or not rows[i]["state"]["active"]:return None
    fs=game["features"].copy()
    cfg=fs.pop("restart_receiver_risk")
    x,_,_=observed(rows,i,start,fs["restart_flight"])
    m=cfg["probability"]
    logit=m["coef"][0]+sum(w*max(-6,min(6,(v-u)/s)) for v,u,s,w in zip(x,m["mean"],m["scale"],m["coef"][1:],strict=True))
    if 1/(1+exp(min(30,max(-30,-logit))))<cfg["threshold"]:return None
    fs["restart_reception"]=cfg
    return defend(dict(game,features=fs),i)


def messages(game,i):
    cue=briefing(game,i)
    if cue:return [dict(role="system",content=game["features"]["restart_receiver_risk"]["system"]),dict(role="user",content=cue[0])]
