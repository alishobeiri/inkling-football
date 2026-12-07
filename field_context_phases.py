"""Choose the form of the observation from the visible phase and location of play."""
def phase(s):
    if s["mode"]!="normal" or s["active"]==0:
        return "restarts and goalkeeper"
    side,owner=s["possession"]
    x,y=s["ball"][:2]
    if side!=0:
        if x<-.62 and abs(y)<.23:
            return "central threat near our goal"
        return "defending in our half" if x<0 else "pressing in their half"
    if owner!=s["active"]:
        return "off-ball support"
    return "playing out of defense" if x<-.35 else "midfield possession" if x<.5 else "attacking third"


def messages(game, index):
    cfg=game["features"]["field_context_phases"]
    if phase(game["decisions"][index]["state"]) in cfg["use_geometry"]:
        from choice_context import messages as describe_field
        return describe_field(dict(game,system_prompt=cfg["geometry_system"]),index)
    from demonstration_scout import messages as describe_rank
    return describe_rank(game,index)
