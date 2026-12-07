"""Change Inkling's tactical briefing after taking a lead, using the visible clock and score."""
from shot_button import match_horizon as default_horizon


def select(game,index):
    features=game["features"].copy()
    rule=features.pop("lead_management")
    state=game["decisions"][index]["state"]
    ahead=state["score"][0]-state["score"][1]
    if ahead>=rule["lead"] and state["steps_left"]<=rule["from_steps_left"]:
        return dict(game,features=features),2
    scout=features["demonstration_scout"].copy()
    scout.pop("scope",None)
    return dict(game,features={"demonstration_scout":scout},system_prompt=rule["attacking_system"]),1


def match_horizon(game,index,action,nominal,timing):
    if "lead_management" in game.get("features",{}):
        game,nominal=select(game,index)
        timing=game["features"].get("cadence",{})
    return default_horizon(game,index,action,nominal,timing)
