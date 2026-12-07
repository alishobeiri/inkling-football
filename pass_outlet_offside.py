"""Compare the current pass with turning toward a reachable onside outlet."""
from functools import lru_cache
from hashlib import sha256
from math import dist
from pathlib import Path

import numpy as np

from moving_offside import projection
from native_pass_target import dist as distribution, geometry
from offside_attempt import initial_request
from offside_guard import onside_outlet
from onside_passing import POWER, margin
from passing_targets import held_key, receivers
from phase_controls import keys_for
from sampling_protocol import DELIBERATION, MENU_SUFFIX
from tactical_context import lane_gap, xy

SYSTEM = ("You control @ and attack right. Compare a pass now with turning to a named outlet. "
          "A directional pass can select a different runner. Offside is judged at contact. "
          "Keep the ball when the direct pass has little upside. Take a worthwhile scoring chance. "
          + DELIBERATION + MENU_SUFFIX)
LABELS = keys_for(True, True, True)


@lru_cache(maxsize=2)
def weights(path, checksum):
    path = Path(__file__).parent / path
    if sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError("Pass-target weights differ from the frozen player")
    with np.load(path, allow_pickle=False) as data:
        return data["mean"], data["scale"], data["w"]


def describe_target(state, shirt):
    origin = xy(state["ours"][state["active"]])
    pos = xy(state["ours"][shirt])
    rivals = [xy(p) for p, active in zip(state["theirs"], state["theirs_active"]) if active]
    advance = (pos[0] - origin[0]) * 54.4
    clearance = lane_gap(origin, pos, rivals) * 54.4
    space = min(dist(p, pos) for p in rivals) * 54.4
    return (f"#{shirt}, {advance:+.0f} m upfield, {dist((1, 0), pos)*54.4:.0f} m to goal, "
            f"{clearance:.0f} m lane clearance, {space:.0f} m to marker")


def choice(rows, i, key, cfg):
    s = rows[i]["state"]
    n = s["active"]
    if (n <= 0 or s["mode"] != "normal" or s["possession"] not in ([0,n],[-1,-1])
            or sum(s["theirs_active"]) < 2 or key == "w"):
        return
    for j in range(i-1, max(-1,i-7), -1):
        prior = rows[j]
        z = prior["state"]
        if (z["active"] != n or z["mode"] != "normal" or z["score"] != s["score"]
                or z["possession"] not in ([0,n],[-1,-1])):
            break
        tag = prior.get("target_comparison", {})
        if tag.get("pass_outlet") != "start":
            continue
        aim, shirt = tag["move"], tag["shirt"]
        age = i-j
        expected = [aim, aim, "p", aim, aim, aim]
        if ([r["reply"] for r in rows[j:i]] != expected[:age] or not s["ours_active"][shirt]
                or (age<=2 and (s["possession"] != [0,n] or margin(s,shirt)>0 or projection(s,shirt,2)>0))):
            return
        move = "p" if age == 2 else aim
        if key == move:
            return
        action = ("play short ground pass" if age == 2 else
                  "keep aiming through the kick" if age > 2 else "finish turning before the pass")
        text = (f"@ #{n} chose an onside outlet toward #{shirt}. "
                f"{move}={action} toward #{shirt} | {key}={LABELS[key].replace('_',' ')}")
        return text, dict(pass_outlet="follow", start=j, move=move, original=key, shirt=shirt)
    head = held_key(s)
    if (key not in POWER or not head or not initial_request(rows,i)
            or not any(active and j!=n and margin(s,j)>0 for j,active in enumerate(s["ours_active"]))):
        return
    x, mask, _, _ = geometry(rows,i,key)
    mean, scale, w = weights(cfg["path"],cfg["sha256"])
    odds = distribution(np.clip((x-mean)/scale,-7,7)[None],mask[None],w)[0]
    beyond = [j for j in range(len(mask)) if mask[j] and margin(s,j)>0]
    risk = sum(odds[j] for j in beyond)
    if risk < cfg["threshold"]:
        return
    pitch = receivers(s, rows[i-1]["state"] if i else None)
    outlet = onside_outlet(s, pitch)
    if not outlet or outlet[1] == head:
        return
    _, aim, shirt = outlet
    runner = max(beyond, key=odds.__getitem__)
    text = (f"@ #{n}. Estimated chance the current pass targets someone already beyond the line "
            f"{risk:.0%}. #{runner} is {margin(s,runner):.1f} m beyond it. ")
    if cfg["variant"] == "upside":
        direct = max((j for j in range(len(mask)) if mask[j] and j not in beyond), key=odds.__getitem__)
        text += (f"Score {s['score'][0]}–{s['score'][1]}. Direct onside possibility "
                 f"({odds[direct]:.0%} of targets): {describe_target(s,direct)}. "
                 f"Alternative: {describe_target(s,shirt)}. ")
    options = [f"{key}={LABELS[key].replace('_',' ')} on current heading",
               f"{aim}=turn {LABELS[aim]} toward onside #{shirt} for a short ground pass"]
    if (s["steps_left"]+n)%2:
        options.reverse()
    return text+" | ".join(options), dict(pass_outlet="start",move=aim,original=key,shirt=shirt)
