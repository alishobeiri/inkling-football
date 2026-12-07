"""Ask Inkling to resolve closely ranked defensive actions using the pitch geometry."""
import numpy as np

from demonstration_context import measurements
from demonstration_scout import scores, weights
from match_field_context import TACTICS, describe
from player_context import ACTION_KEYS, KEY_TO_ACTION

RULES = TACTICS + (" Two plausible buttons appear in fixed control order. Use the pitch to decide whether "
                  "to close the carrier, screen the route to goal, or change the held controls.")


def messages(game, index):
    rows = game["decisions"]
    s = rows[index]["state"]
    if s["mode"] != "normal" or s["possession"][0] != 1 or s["ball"][0] >= 0 or s["active"] == 0:
        return None
    f = measurements(s, rows[max(0,index-4):index])
    scout = game["features"]["demonstration_scout"]
    logits = scores(f, weights(scout["path"],scout["sha256"]))
    first, second = np.argsort(-logits)[:2]
    if logits[first]-logits[second] > game["features"]["defensive_choice"]["max_gap"]:
        return None
    keys = [ACTION_KEYS[i] for i in sorted((first,second))]
    menu = " | ".join(f"{key}={KEY_TO_ACTION[key].replace('_',' ')}" for key in keys)
    text = describe(s,f) + " Options in fixed order: " + menu
    return [{"role":"system","content":game["features"]["defensive_choice"]["system"]},
            {"role":"user","content":text}]
