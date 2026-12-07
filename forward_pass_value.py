"""Compare a forward carry and a loft using their estimated full-match outcomes."""
from math import dist, hypot

import numpy as np

from early_ground_outlet import BUTTONS, carry_features, probability
from pass_release_routes import route
from passing_targets import held_key
from phase_controls import keys_for, options
from sampling_protocol import MENU_SUFFIX, displayed_keys
from short_pass_projection import projected
from shot_preparation import metres

SYSTEM = (
    "You control @ in a hard 11-a-side match. Compare the forward carry and the forward high pass. "
    "The forecasts summarize what followed each button in earlier replayed matches. "
    "Use the pressure, passing space and score to choose one displayed button." + MENU_SUFFIX
)
WEIGHTS = np.array([1., -1.5, .75, 1.])


def scene(rows, index):
    state = rows[index]["state"]
    heading = held_key(state)
    if heading not in ("6", "9", "3"):
        return None
    target = route(state, heading, "h")
    if not target or not target["shirt"] or target["offside"] or target["gain"] < 8:
        return None
    ball = metres(state["ball"])
    destination = projected(state, "ours", target["shirt"], 4)
    rivals = [metres(p) for p, on in zip(state["theirs"], state["theirs_active"]) if on]
    blockers = sum(ball[0] < x < destination[0] and abs(y - ball[1]) < 8 for x, y in rivals)
    n = state["active"]
    vx, vy = metres(state["ours_direction"][n])
    ground = route(state, heading, "p")
    carry = carry_features(rows, index, "6")
    vector = [state["ball"][0], abs(ball[1]), carry[0], *carry[8:25], int(heading == "6"), vx, abs(vy),
              target["gain"], target["lane"], target["room"], abs(destination[1]), dist(ball, destination), blockers,
              ground["gain"] if ground else 0, ground["lane"] if ground else 0, ground["room"] if ground else 0,
              int(state["ours_roles"][n] in (1, 2, 3)), int(state["ours_roles"][target["shirt"]] in (5, 6, 7, 8, 9))]
    return vector, target, heading, blockers


def coordinates(rows, index, opportunity=None):
    state = rows[index]["state"]
    _, target, heading, blockers = opportunity or scene(rows, index)
    n = state["active"]
    origin = metres(state["ours"][n])
    vx, vy = metres(state["ours_direction"][n])
    nearest = sorted((dist(origin, metres(p)), j) for j, (p, on) in
                     enumerate(zip(state["theirs"], state["theirs_active"])) if on)
    gap, opponent = nearest[0]
    closing = dist(projected(state, "ours", n, 3), projected(state, "theirs", opponent, 3)) - gap
    age = 0
    for row in reversed(rows[max(0, index-11):index]):
        if row["state"]["possession"] != [0, n] or row["state"]["mode"] != "normal":
            break
        age += 1
    score = state["score"][0] - state["score"][1]
    return [state["steps_left"]/3000, min(3, score), float(score > 0), origin[0], abs(origin[1]), gap,
            closing, nearest[1][0], target["gain"], target["room"], target["lane"], blockers,
            float(heading == "6"), hypot(vx, vy), age, sum(g < 7 for g, _ in nearest),
            int(state["ours_roles"][n] in (1, 2, 3))]


def predictions(x, head):
    z = np.clip((np.asarray(x) - head["mean"]) / head["scale"], -4, 4)
    return z @ head["weights"] + head["bias"]


def carry_room(s):
    me = metres(s["ours"][s["active"]])
    opponents = [j for j, on in enumerate(s["theirs_active"]) if on]
    corridor = min(dist((me[0]+d, me[1]), projected(s, "theirs", j, d/.65))
                   for d in (1., 2., 3., 4., 5.) for j in opponents)
    near = min(dist(me, metres(s["theirs"][j])) for j in opponents)
    return near, corridor


def coaching_text(rows, index, opportunity=None, room=None):
    from player_context import KEY_TO_ACTION
    s = rows[index]["state"]
    _, target, heading, blockers = opportunity or scene(rows, index)
    n = s["active"]
    me = metres(s["ours"][n])
    near, corridor = room or carry_room(s)
    carry = f"6=carry straight ahead; nearest opponent to the next 5 m of your projected path {corridor:.1f} m"
    loft = (f"h=loft {KEY_TO_ACTION[heading].replace('_',' ')}; possible onside receiver "
            f"{target['gain']:.0f} m upfield, projected opponent gap {target['room']:.1f} m")
    a, b = (carry, loft) if (s["steps_left"] + n) % 2 == 0 else (loft, carry)
    return (f"@ #{n} has the ball {54.4+me[0]:.0f} m from our own goal line, score {s['score'][0]}-{s['score'][1]}. "
            f"Nearest challenger {near:.1f} m. There are {blockers} opponents in the forward channel. "
            f"These distances are estimates. {a} | {b}")


def offer(rows, index, config):
    opportunity = scene(rows, index)
    if not opportunity:
        return None
    geometry, target, heading, blockers = opportunity
    if not blockers or target["room"] < 2 or probability(geometry, config["opportunity"]) < config["opportunity_cut"]:
        return None
    tag = {"source":"forward_pass_value","original":"6","receiver":target["shirt"]}
    if config.get("presentation") == "coach":
        s = rows[index]["state"]
        room = carry_room(s)
        if config.get("protect_two_goal_lead") and s["score"][0]-s["score"][1]>=2:
            if min(round(v,1) for v in room) > round(target["room"],1):
                return None
        return coaching_text(rows, index, opportunity, room), tag
    x = coordinates(rows, index, opportunity)
    delta = predictions(x, config["head"])
    if delta @ WEIGHTS < config["cut"]:
        return None
    state = rows[index]["state"]
    estimated_clean = 100 * min(1, max(-1, float(delta[3])))
    direction = {"6": "straight upfield", "9": "diagonally upfield toward the top touchline",
                 "3": "diagonally upfield toward the bottom touchline"}[heading]
    choices = ["6=carry straight upfield", f"h=loft {direction}"]
    if (state["steps_left"] + state["active"]) % 2:
        choices.reverse()
    text = (f"Minute {min(89, int(index*90/3000))}, score {state['score'][0]}-{state['score'][1]}. "
            f"@ #{state['active']} has the ball. Nearest challenger {x[5]:.1f} m. "
            f"{blockers} in the forward channel. Possible onside receiver #{target['shirt']} is "
            f"{target['gain']:.0f} m upfield with {target['room']:.1f} m of projected room. "
            f"Compared with carrying, the pass estimates {delta[0]:+.1f} goals for, {delta[1]:+.1f} goals against, "
            f"and {estimated_clean:+.0f} percentage points in the chance of winning with a clean sheet. "
            + " | ".join(choices))
    return text, tag


def reconsider(game, index, original, config):
    rows = game["decisions"]
    row = rows[index]
    state = row["state"]
    n = state["active"]
    if (original != "6" or not n or state["possession"] != [0,n] or state["mode"] != "normal"
            or state["ball"][0] >= 0
            or set(row) - {"state","frame","reply","action"}):
        return None
    if config.get("per_reception"):
        # Continue the same decision through a briefly loose ball. A different
        # owner, restart or score opens a new opportunity for the carrier.
        for j in range(index-1,-1,-1):
            old=rows[j]
            s=old["state"]
            if s["mode"]!="normal" or s["score"]!=state["score"] or s["possession"] not in ([0,n],[-1,-1]):
                break
            if old.get("forward_pass_value"):
                return None
    elif (index % 10 or state["score"][1] or state["steps_left"] < 300
          or any(r.get("forward_pass_value") for r in rows[max(0,index-299):index])):
        return None
    from player_context import messages_at
    normal = messages_at(game, index)[-1]["content"]
    if "From past demonstrations" not in normal or "our carrier" not in normal:
        return None
    menu = displayed_keys(normal, keys_for(*options(game["features"])))
    if len(menu) != 2 or "6" not in menu or any(k not in BUTTONS for k in menu):
        return None
    return offer(rows, index, config)
