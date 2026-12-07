"""Describe a short passing outlet and the nearby pressure when protecting a second-half lead."""
from math import hypot

from demonstration_context import measurements
from demonstration_scout import scores, weights
from passing_targets import held_key, receiver_on_heading, receivers
from player_context import ACTION_KEYS, KEY_TO_ACTION
from tactical_context import KEYS, lane_gap, xy


def messages(game, index):
    rows = game["decisions"]
    s = rows[index]["state"]
    n = s["active"]
    if (s["steps_left"] > 1500 or s["score"][0] <= s["score"][1] or not n
            or s["mode"] != "normal" or s["possession"] != [0, n]):
        return None
    mx, my = xy(s["ours"][n])
    if mx < -.45 or mx > .63:
        return None
    opponents = [xy(p) for p, on in zip(s["theirs"], s["theirs_active"]) if on]
    near = min(hypot(x-mx, y-my) for x, y in opponents)
    if near > .20:
        return None
    _, _, targets = receivers(s, rows[index-1]["state"] if index else None)
    offside = max(0, s["ball"][0], sorted(x for x, _ in opponents)[-2])
    held = held_key(s)
    best = None
    for key in KEYS:
        i, x, y = receiver_on_heading(mx, my, targets, key, .16)
        distance = hypot(x-mx, y-my)
        if (not i or not .085 < distance < .38 or x < mx-.16 or x < -.52
                or s["ours"][i][0] > offside+.002 or key != held and near < .075):
            continue
        space = min(hypot(a-x,b-y) for a,b in opponents)
        lane = lane_gap((mx,my), (x,y), opponents)
        if space < .11 or lane < .055 + .08*distance:
            continue
        value = min(.25, space) + min(.17, lane) + .38*(x-mx) - .15*distance + .07*(key==held)
        if best is None or value > best[0]:
            best = value, key, x-mx
    if best is None:
        return None
    _, key, progress = best
    pass_key = "p" if key == held else key
    info = game["features"]["demonstration_scout"]
    ranked = scores(measurements(s, rows[max(0,index-4):index]), weights(info["path"], info["sha256"]))
    usual = ACTION_KEYS[int(ranked.argmax())]
    if usual == pass_key:
        return None
    move = "ahead" if progress > .08 else "behind" if progress < -.04 else "square"
    receiver = f"an unmarked teammate {move} with an open short passing lane"
    pass_text = "short pass to this teammate now" if held == key else "turn toward the teammate to set up the pass"
    phase = "One opponent is within four metres" if near < .074 else "The nearest marker is within eleven metres"
    choices = {pass_key: pass_text, usual: KEY_TO_ACTION[usual].replace("_", " ")}
    menu = " | ".join(f"{k}={choices[k]}" for k in ACTION_KEYS if k in choices)
    text = f"We lead in the second half. @ has the ball. {phase}. You have {receiver}. {menu}."
    return [{"role":"system","content":game["features"]["possession_outlet"]["system"]},
            {"role":"user","content":text}]
