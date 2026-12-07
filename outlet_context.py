"""Show the immediate passing and clearance options when a defender regains under pressure."""
from math import hypot

from passing_targets import held_key
from tactical_context import xy


def report(game, index, cfg):
    from player_context import messages_at
    features = game["features"].copy()
    features.pop("outlet_coaching")
    base = messages_at(dict(game, features=features), index)
    row = game["decisions"][index]
    s = row["state"]
    n = s["active"]
    if s["mode"] != "normal" or not n or s["possession"] != [0, n]:
        return base
    x, y = xy(s["ours"][n])
    if x > -1/3:
        return base
    opponents = [xy(p) for p, on in zip(s["theirs"], s["theirs_active"]) if on]
    if not opponents or min(hypot(ox-x, oy-y) for ox, oy in opponents) > .085:
        return base
    # Pressure can remain held on a regain. Let the player see what can be done with the ball on this tick.
    menu = base[1]["content"]
    if menu.startswith("Personal pressure is still held") or menu.startswith("Teammate pressure is still held"):
        from game_management import report as control_menu
        menu = control_menu(s, features) + " | " + menu.split(". ", 1)[1].split(" | ")[0]
    if "s=" not in menu:
        menu += " | s=attempt an immediate clearance"
    lane = "blocked" if any(0 <= ox-x < .11 and abs(oy-y) < .045 for ox, oy in opponents) else "open"
    heading = held_key(s) or "none"
    note = f"Own defensive third, opponent within five metres. First few metres straight ahead {lane}. Held direction {heading}."
    return [base[0], {"role":"user","content":f"{note}\n{cfg['advice']}\n{menu}"}]
