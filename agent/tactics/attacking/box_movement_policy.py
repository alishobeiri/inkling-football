"""Choose a genuinely different running direction when the current movement is already held."""
from pathlib import Path

from action_availability import held_buttons, inactive_buttons
from box_entry_read import SYSTEM, observation, opening
from hard_demonstration_read import logits
from hard_event_metrics import screened
from match_store import digest
from outlet_pass_intent import pair
from passing_targets import held_key
from player_context import ACTION_KEYS


def runtime():
    return {name: digest(Path(__file__).with_name(name + ".py").read_text())
            for name in ("box_movement_policy", "hard_event_metrics", "passing_targets")}


def alternative(game, tick, usual):
    rows = game["decisions"]
    features = game["features"]
    state = rows[tick]["state"]
    heading = held_key(state)
    continuing = {"5", *held_buttons(state)}
    carrier = state["possession"][1]
    if not heading or usual not in continuing or any(
            shirt and on and screened(state, shirt, carrier) for shirt, on in enumerate(state["ours_active"])):
        return None
    model = features["box_entry_read"]
    scores = logits(rows, tick, features["demonstration_scout"], model["spatial"], model)
    unavailable = inactive_buttons(state) | {"p", "l", "h", "s", "d"}
    legal = [usual, *(k for k in ACTION_KEYS if k != usual and k not in unavailable)]
    ordered = sorted(legal, key=lambda k: -scores[ACTION_KEYS.index(k)])
    if ordered[0] in continuing:
        return next(k for k in ordered if k in "12346789" and k != heading)


def reconsider(game, tick, usual, choose):
    features = game["features"]
    if not features.get("compare_distinct_box_directions"):
        if features.get("choose_box_scheme_by_cover"):
            from box_entry_scheme import reconsider as previous
        else:
            from box_entry_read import reconsider as previous
        return previous(game, tick, usual, choose)
    row = game["decisions"][tick]
    state = row["state"]
    if not opening(game.setdefault("box_entry_read_memory", {}), tick, state):
        return usual
    proposed = alternative(game, tick, usual)
    if proposed is None:
        return usual
    text = observation(state, (usual, proposed), features["defend_wide_delivery"]["approach_model"])
    selected = choose(pair(SYSTEM, text))
    if selected not in (usual, proposed):
        raise ValueError("Unlisted defensive running direction")
    row["box_entry_read"] = dict(original=usual, alternative=proposed, observation=text)
    return selected
