"""Offer an upfield clearance on a defensive first touch and track the direction Inkling actually chose."""
from demonstration_context import measurements
from demonstration_scout import scores, weights
from player_context import ACTION_KEYS, KEY_TO_ACTION


def messages(game, index):
    rows = game["decisions"]
    s = rows[index]["state"]
    n = s["active"]
    if n == 0 or s["mode"] != "normal" or s["possession"] != [0, n]:
        return None
    start = index
    while start > 0 and index - start < 7:
        past = rows[start - 1]["state"]
        if past["mode"] != "normal" or past["possession"] != [0, n] or past["active"] != n:
            break
        start -= 1
    age = rows[index]["frame"] - rows[start]["frame"]
    if age >= 7:
        return None
    first = rows[start]["state"]
    bx, by = first["ball"][:2]
    rule = game["features"]["wide_clearance"]
    if not rule["minimum_x"] < bx < -.42:
        return None
    wide = "9" if by < 0 else "3"
    if age and rows[start]["reply"] != wide:
        return None
    recent = [r["reply"] for r in rows[start:index]]
    if any(k != wide for k in recent[:3]) or any(k != "h" for k in recent[3:]):
        return None
    cfg = game["features"]["demonstration_scout"]
    facts = measurements(s, rows[max(0, index-4):index])
    ranks = scores(facts, weights(cfg["path"], cfg["sha256"]))
    customary = ACTION_KEYS[int(ranks.argmax())]
    route = "upper" if wide == "9" else "lower"
    if age < 3:
        proposed = wide
        detail = f"Face diagonally upfield toward the {route} wing to prepare a clearance"
    else:
        proposed = "h"
        detail = f"You aimed upfield toward the {route} wing. Lift the ball clear in that direction"
    options = {proposed: detail}
    if customary != proposed:
        options[customary] = KEY_TO_ACTION[customary].replace("_", " ")
    else:
        alternative = ACTION_KEYS[int(ranks.argsort()[-2])]
        options[alternative] = KEY_TO_ACTION[alternative].replace("_", " ")
    pressure = "within tackling distance" if facts["nearest defender distance"] < 4 else "several steps away"
    text = (f"@ has just received the ball in our defensive third. Nearest opponent {pressure}. "
            + " | ".join(f"{key}={label}" for key, label in options.items()))
    return [{"role": "system", "content": game["system_prompt"]}, {"role": "user", "content": text}]
