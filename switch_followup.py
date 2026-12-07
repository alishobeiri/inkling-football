"""Apply the specified first button only after an observed, successful defensive switch."""
from pressure_controls import PRESSURE_RULES
from sampling_protocol import MENU_SUFFIX

SYSTEM = "You control @. Execute the single displayed native button for this switch experiment.\n" + PRESSURE_RULES + MENU_SUFFIX


def transferred(rows, i):
    if i == 0:
        return False
    previous = rows[i-1]
    old, now = previous["state"], rows[i]["state"]
    return (previous.get("reply") == "w" and old["mode"] == now["mode"] == "normal"
            and old["score"] == now["score"] and old["possession"][0] == 1
            and now["possession"][0] != 0 and now["active"] not in (0, old["active"]))


def messages(game, i):
    mode = game["features"]["switch_followup"]
    if mode not in ("pressure", "protect_lead"):
        return None
    rows = game["decisions"]
    if transferred(rows, i):
        ours, theirs = rows[i]["state"]["score"]
        if mode == "protect_lead" and ours <= theirs:
            return None
        text = "The requested switch moved control to the new defender. c=press with this player"
    elif i and rows[i-1].get("reply") == "c" and "pressure" in rows[i]["state"]["sticky"]:
        text = "The defender has pressed for one decision. C=release pressure"
    else:
        return None
    return [dict(role="system", content=SYSTEM), dict(role="user", content=text)]
