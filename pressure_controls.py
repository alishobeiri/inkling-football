"""Opt in to four native pressure controls in addition to GRF's original nineteen."""
from functools import lru_cache

PRESSURE_KEYS = {"c": "pressure", "C": "release_pressure",
                 "b": "team_pressure", "B": "release_team_pressure"}
PRESSURE_RULES = ("Pressure controls: c=press their carrier with @, C=release that press, "
                  "b=call a teammate to press, B=release teammate pressure. "
                  "Pressure stays held until released. Choose one listed key.")


def keys_for(enabled):
    from player_context import KEY_TO_ACTION
    return {**KEY_TO_ACTION, **PRESSURE_KEYS} if enabled else KEY_TO_ACTION


@lru_cache(maxsize=2)
def native_controls(enabled):
    from gfootball.env import football_action_set as native
    name = "default"
    if enabled:
        name = "inkling_pressure"
        by_name = {str(action): action for action in native.full_action_set}
        native.action_set_dict[name] = native.action_set_v1 + [by_name[a] for a in PRESSURE_KEYS.values()]
    actions = native.get_action_set({"action_set":name})
    indices = {str(action):i for i,action in enumerate(actions)}
    assert set(indices) == set(keys_for(enabled).values())
    sticky = [str(a) for a in native.get_sticky_actions({"action_set":name})]
    return name, indices, sticky
