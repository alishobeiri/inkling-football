"""Offer the early outlet only when the existing concession forecast flags this approach."""
from concession_risk import features,predict
from demonstration_scout import weights
from first_time_regain_outlet import choice


def offer(rows,i,key,cfg):
    result=choice(rows,i,key,"early")
    if not result:
        return
    text,tag=result
    if tag["regain_outlet_timing"]=="follow":
        return result
    x=features(rows[i]["state"])
    if x is not None and predict(x,weights(cfg["path"],cfg["sha256"]))>=cfg["threshold"]:
        return text,tag
