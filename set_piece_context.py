"""Expose the direction of a restart and the central shooting window before Inkling chooses a key."""
from tactical_context import direction,xy


def report(state, features):
    from game_management import report as manager
    from possession_context import report as attack
    from match_context import report as base
    text=(manager if "phases" in features else attack if "attack" in features else base)(state,features)
    cfg=features["situations"]
    mode=state["mode"]
    x,y=state["ball"][:2]
    held=next((d for d in state["sticky"] if d in
               ("right","top_right","bottom_right","left","top_left","bottom_left","top","bottom")),None)
    if (cfg.get("restart") and text.startswith("Our ") and mode in ("free_kick","goal_kick","throw_in")
        and (x<-.28 or cfg["restart"]=="all")):
        facing=held in ("right","top_right","bottom_right")
        if not facing:
            return ("Our deep restart. Held aim points away from the attacking end. "
                    "6=face upfield before passing | l=kick in current direction toward our own half")
        return ("Our deep restart. Facing upfield. l=long distribution upfield | "
                "p=short restart to a nearby teammate | h=lofted clearance")
    if mode=="corner" and cfg.get("aim_corner") and text.startswith("Our "):
        target=direction((.88,0),xy(state["ball"]))
        from player_context import KEY_TO_ACTION
        if held!=KEY_TO_ACTION[target]:
            return f"Our corner. {target}=face central teammates in the box | h=deliver along current heading"
        return "Our corner. Facing central teammates. h=lofted delivery | p=short corner"
    if state["possession"] != [0,state["active"]] or mode!="normal":
        return text
    pos=state["ours"][state["active"]]
    addendum=cfg.get("attacking_addendum","")
    trigger=cfg.get("when","always")
    if pos[0]>.02 and addendum and (trigger=="always" or state["score"][0]<=state["score"][1] and
                                      (trigger=="not_ahead" or state["steps_left"]<1500)):
        central=pos[0]>=.72 and abs(pos[1])<=.14
        text+=("\nIn their half. Central shooting window "+("reached" if central else "not yet reached")+
               ". "+addendum)
    return text
