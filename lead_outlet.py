"""Offer a high-probability ground pass while defending a clean two-goal lead."""
from demonstration_scout import weights
from passing_lanes import options,forecasts
from player_context import KEY_TO_ACTION

GUIDE=("Play for a clean win. When we have a two-goal lead, use an open short outlet if it offers "
       "a good chance of keeping the ball. Preserve a good scoring opportunity. You choose the kick "
       "and then its direction, one native button at a time.")


def plan(game,index,cfg):
    from concession_risk import messages as base
    rows=game["decisions"];s=rows[index]["state"];n=s["active"]
    if (s["score"][0]<2 or s["score"][1]!=0 or not n or s["possession"]!=[0,n] or
            s["mode"]!="normal" or not -.68<s["ball"][0]<.5):return None
    normal=base(game,index)[-1]["content"].split("preference is ")[1][0]
    if normal not in ("h","l","s"):return None
    plans={p["kick"]:p for p in options(s)}
    if "p" not in plans:return None
    p=plans["p"];f=p["facts"]
    if f["progress"] < -6 or f["distance"] > 21:return None
    net=weights(cfg["path"],cfg["sha256"])
    receipt,deep=forecasts(p,net)
    if receipt<.65 or deep>.10:return None
    if normal in plans:
        alt,_=forecasts(plans[normal],net)
        if receipt-alt<.10:return None
    return p,normal


def messages(game,index):
    rows=game["decisions"];s=rows[index]["state"];cfg=game["features"]["lead_outlet"]
    if s["score"][0]<2 or s["score"][1]!=0 or s["mode"]!="normal" or not s["active"]:return None
    last=rows[index-1] if index else None
    # Reconstruct the prior opportunity only after an actual short-pass press.
    if (last and last.get("reply")=="p" and last["state"]["active"]==s["active"] and
            s["possession"][0]!=1 and last["state"]["score"]==s["score"]):
        prev=plan(game,index-1,cfg)
        if prev:
            p,_=prev;k=p["aim"]
            text=f"@ started the short outlet. {k}=aim toward the open teammate | 5=leave the current aim"
            return [dict(role="system",content=cfg["system"]),dict(role="user",content=text)]
    event=plan(game,index,cfg)
    if event is None:return None
    p,k=event
    angle="forward" if p["facts"]["progress"]>3 else "across the pitch" if p["facts"]["progress"]>=-3 else "slightly back"
    text=(f"We lead by at least two with a clean sheet. A short outlet {angle} is open under pressure. "
          f"The estimated completion chance is at least 65%. p=play the short outlet | {k}={KEY_TO_ACTION[k].replace('_',' ')}")
    return [dict(role="system",content=cfg["system"]),dict(role="user",content=text)]
