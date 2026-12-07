"""Screen the likely receiver of each displayed pass before Inkling chooses a button."""
from math import dist

from moving_offside import projection
from onside_passing import POWER, margin
from passing_targets import held_key, receivers, receiver_on_heading
from phase_controls import keys_for, options
from sampling_protocol import MENU_SUFFIX, displayed_keys
from tactical_context import KEYS, direction, lane_gap, xy

SYSTEM = ("You control @ and attack right. Judge offside when a teammate plays the ball. "
          "In their half a receiver beyond both the ball and the second-last opponent is offside. "
          "Level is onside. An onside runner can sprint beyond the line after the kick. "
          "Choose an onside outlet, carry or wait for the runner to come back. "
          "Choose one displayed button." + MENU_SUFFIX)
# Estimated time from a button press to kick contact, fitted to recorded ball releases.
CONTACT = {"p": 2, "l": 2, "h": 3}


def can_deliver(s):
    n = s["active"]
    if s["mode"] not in ("normal", "free_kick") or n < 0 or sum(s["theirs_active"]) < 2:
        return False
    if s["possession"] == [0, n]:
        return True
    if s["possession"][0] != -1:
        return False
    ball = xy(s["ball"])
    gap = dist(xy(s["ours"][n]), ball) * 54.4
    if s["mode"] == "free_kick":
        return gap < 3 and all(dist(xy(p), ball)*54.4 > gap for p, on in zip(s["theirs"], s["theirs_active"]) if on)
    return gap < 2 and s["ball"][2] < 1.6


def risky(s, target, key):
    return margin(s, target) > 0 or projection(s, target, CONTACT[key]) > 0


def onside_outlet(s, pitch):
    x, y, targets = pitch
    opponents = [xy(p) for p, on in zip(s["theirs"], s["theirs_active"]) if on]
    choices = []
    for aim in KEYS:
        n, px, py = receiver_on_heading(x, y, targets, aim, POWER["p"])
        length = dist((x, y), (px, py))*54.4
        if not 3 <= length <= 25 or direction((px, py), (x, y)) != aim or risky(s, n, "p"):
            continue
        room = min(dist(p, (px, py)) for p in opponents)*54.4
        lane = lane_gap((x, y), (px, py), opponents)*54.4
        if lane >= 2 and room >= 3:
            value = min(room, 8) + min(lane, 6) + 0.08*(px-x)*54.4 - 0.05*length
            choices.append((value, aim, n))
    return max(choices) if choices else None


def briefing(game, i, base=None):
    rows = game["decisions"]
    s = rows[i]["state"]
    if not can_deliver(s):
        return None
    teammates = [n for n, on in enumerate(s["ours_active"]) if on and n != s["active"]]
    if not teammates:
        return None
    # All passes share the same offside line for a given contact time.
    at_risk = {k: {n for n in teammates if risky(s, n, k)} for k in POWER}
    if not any(at_risk.values()):
        return None
    fs = game["features"].copy()
    fs.pop("offside_guard")
    if base is None:
        from player_context import messages_at
        base = messages_at(dict(game, features=fs), i)
    normal = base[-1]["content"]
    controls = keys_for(*options(fs))
    keys = displayed_keys(normal, controls)
    if not keys.keys() & POWER.keys():
        return None
    pitch = receivers(s, rows[i-1]["state"] if i else None)
    head = held_key(s)
    blocked = {}
    for k in keys.keys() & POWER.keys():
        if not at_risk[k]:
            continue
        # Without a held direction the engine uses body facing, which raw observations omit.
        aims = (head,) if head else KEYS
        targets = {receiver_on_heading(*pitch, aim, POWER[k])[0] for aim in aims}
        unsafe = targets & at_risk[k]
        if unsafe:
            blocked[k] = unsafe
    if not blocked:
        return None
    usual = normal.split("preference is ", 1)[1][0] if "preference is " in normal else next(iter(keys))
    labels = {k: name.replace("_", " ") for k, name in keys.items() if k not in blocked}
    outlet = onside_outlet(s, pitch)
    if outlet:
        _, aim, n = outlet
        if aim == head:
            labels["p"] = f"short pass to onside #{n}"
        else:
            labels[aim] = f"aim at onside #{n} for a short pass"
    if s["mode"] == "free_kick" and not outlet:
        # A direction button changes the free-kick aim without taking the kick.
        labels["4"] = "aim back toward our half"
    labels.setdefault("5", "keep current controls and reassess the run")
    if set(labels) == {"5"} and s["mode"] == "normal":
        labels["8" if s["ball"][1] > 0 else "2"] = "carry across the pitch"
    players = ", ".join("#"+str(n) for n in sorted(set.union(*blocked.values())))
    cue = (f"The pass could reach {players} beyond the line. Set the aim first."
           if not head else f"The pass toward {players} risks offside at the kick.")
    text = cue + " " + " | ".join(f"{k}={v}" for k, v in labels.items())
    return text, usual, tuple(labels)


def messages(game, i):
    from player_context import messages_at
    fs = game["features"].copy()
    cfg = fs.pop("offside_guard")
    base = messages_at(dict(game, features=fs), i)
    cue = briefing(game, i, base)
    if cue is None:
        return base
    return [dict(role="system", content=cfg["system"]), dict(role="user", content=cue[0])]
