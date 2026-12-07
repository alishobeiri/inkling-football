"""Describe a likely pass back to the goalkeeper before the defender commits to it."""
from math import hypot

from effective_play import messages as ranked_messages
from passing_targets import held_key, receiver_on_heading, receivers
from player_context import ACTION_KEYS
from tactical_context import lane_gap, xy

GUIDE = (
    "Our goalkeeper is a passing option. Check where the keeper is standing, the passing lane, "
    "and the pressure on @. A loft aimed back at our goal can beat our own keeper. A turn takes "
    "one tick and a tackler can win the ball during it. Choose one of the displayed buttons."
)


def describe(facts, reverse=False):
    kick = facts["kick"]
    wing = facts["turn"]
    keeper = "near our goal line" if facts["on_line"] else "off our goal line"
    pressure = "An opponent is within tackling distance." if facts["pressed"] else "@ has space to turn."
    options = {
        kick: ("lofted" if kick == "h" else "long ground") + " pass, likely to our goalkeeper",
        wing: "turn upfield toward the " + ("upper" if wing == "9" else "lower") + " touchline",
    }
    if facts["short_outfield"]:
        options["p"] = "short ground pass to an outfield teammate, " + (
            "clear lane" if facts["short_clear"] else "opponent in the lane")
    keys = sorted(options, key=ACTION_KEYS.index, reverse=reverse)
    return f"@ has the ball in our half, facing back. Our keeper is {keeper}. {pressure} " + " | ".join(
        f"{key}={options[key]}" for key in keys)


def messages(game, index):
    rows = game["decisions"]
    state = rows[index]["state"]
    shirt = state["active"]
    if (state["mode"] != "normal" or not shirt or state["possession"] != [0, shirt]
            or state["ball"][0] >= 0):
        return None
    heading = held_key(state)
    if heading not in ("7", "4", "1"):
        return None
    base = ranked_messages(game, index)
    kick = base[-1]["content"].split("preference is ")[1][0]
    if kick not in ("h", "l"):
        return base
    x, y, targets = receivers(state, rows[index - 1]["state"] if index else None)
    target, _, _ = receiver_on_heading(x, y, targets, heading, .44 if kick == "h" else .38)
    if target != 0:
        return base
    rivals = [xy(p) for p, active in zip(state["theirs"], state["theirs_active"]) if active]
    short, sx, sy = receiver_on_heading(x, y, targets, heading, .16)
    facts = dict(kick=kick, turn="9" if y < 0 else "3",
                 on_line=(1 + state["ours"][0][0]) * 54.4 < 6,
                 pressed=min(hypot(x - ox, y - oy) for ox, oy in rivals) * 54.4 < 4,
                 short_outfield=short != 0, short_clear=lane_gap((x, y), (sx, sy), rivals) * 54.4 >= 2.5)
    config = game["features"]["keeper_backpass"]
    return [dict(role="system", content=config["system"]),
            dict(role="user", content=describe(facts, config.get("reverse", False)))]
