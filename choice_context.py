"""Show two unordered football controls and the field conditions that distinguish their use."""
import numpy as np

from demonstration_context import leaf, measurements
from demonstration_scout import scores, weights
from player_context import ACTION_KEYS, KEY_TO_ACTION

TACTICS=("Play @ in a full football match. Score to the right and defend the left. You decide every native tick. "
         "The observation lists two commonly used controls in fixed keypad/button order, independent of preference. "
         "Use the geometry to select a button. All 19 native keys are available, including p short pass, "
         "l ground through ball, h loft over defenders and s shoot. Consecutive kick presses affect power.")


def description(pair,conditions):
    a,b=pair
    return (f"Available plays include {a}={KEY_TO_ACTION[a].replace('_',' ')} and "
            f"{b}={KEY_TO_ACTION[b].replace('_',' ')}. {conditions}")


def messages(game,index):
    rows=game["decisions"]
    cfg=game["features"]["unordered_choices"]
    f=measurements(rows[index]["state"],rows[max(0,index-4):index])
    info=cfg["scout"]
    logits=scores(f,weights(info["path"],info["sha256"]))
    pair="".join(ACTION_KEYS[i] for i in sorted(np.argsort(-logits)[:2]))
    tree=cfg["trees"].get(pair)
    facts=tree["descriptions"][str(leaf(f,tree))] if tree else "Use the better play for the current touch."
    return [{"role":"system","content":game["system_prompt"]},{"role":"user","content":description(pair,facts)}]
