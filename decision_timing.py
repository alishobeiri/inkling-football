"""Choose when to read the next visible football observation."""
from math import hypot


def horizon(state, action, nominal, cfg):
    if not cfg:
        return nominal
    team=state["possession"][0]
    mode=state["mode"]
    if mode!="normal":
        return cfg.get("restart",nominal)
    if team==0:
        if action in ("short_pass","long_pass","high_pass","shot"):
            return cfg.get("kick",nominal)
        return cfg.get("attack",nominal)
    if team==1:
        if state["ball"][0]<-.55:
            return cfg.get("danger",cfg.get("defense",nominal))
        return cfg.get("defense",nominal)
    bx,by=state["ball"][:2];x,y=state["ours"][state["active"]]
    if hypot(bx-x,1.54*(by-y))<.10:
        return cfg.get("contest",nominal)
    return cfg.get("loose",nominal)


def changed(state, obs, cfg):
    return bool(cfg.get("react_to_change") and (
        int(obs["active"])!=state["active"] or int(obs["ball_owned_team"])!=state["possession"][0] or
        list(obs["score"])!=state["score"]))
