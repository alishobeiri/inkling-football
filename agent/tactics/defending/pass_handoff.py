"""Identify an opponent's incoming pass for which a different defender can reach the receiver."""
from math import dist

from defensive_switch import SWITCH_RULES
from opponent_receiver import weights
from phase_controls import keys_for, options
from running_ball import ball_at, encode, launch, predictions
from sampling_protocol import displayed_keys
from tactical_context import xy

SYSTEM = ("You control @. Our goal is on the left. When a pass breaks our line, cover the receiver "
          "with the player who can get there first. A switch asks the game to select a defender. "
          "If @ already has a good interception angle, keep it. Choose one displayed button.\n" + SWITCH_RULES)
METRES = 54.4


def defender_distances(state, target, ticks):
    result = {}
    for shirt, (point, velocity, active) in enumerate(zip(
            state["ours"], state["ours_direction"], state["ours_active"])):
        if shirt and active:
            x, y = xy(point)
            vx, vy = xy(velocity)
            lead = min(3, ticks)
            result[shirt] = dist((x + lead * vx, y + lead * vy), target) * METRES
    return result


def opportunity(rows, index, model):
    state = rows[index]["state"]
    if not state["active"] or state["ball"][0] > -.15:
        return None
    stamp = launch(rows, index)
    if stamp is None:
        return None
    release, passer = stamp
    x, mask = encode(state, index - release, passer)
    probs, times = predictions(x, mask, weights(model["path"], model["sha256"]))
    which = int(probs.argmax())
    if not 11 < which < 22 or which == 11 + passer or probs[which] < model["confidence"]:
        return None
    ticks = float(times[which])
    target = ball_at(state, ticks)
    if ticks < 3 or not -.96 < target[0] < -.32 or abs(target[1]) * METRES > 24:
        return None
    distances = defender_distances(state, target, ticks)
    nearest = min(distances, key=distances.get)
    current = distances[state["active"]]
    if current < 6 or current - distances[nearest] < 3 or distances[nearest] > 9:
        return None
    return dict(release=release, passer=passer, runner=which - 11, target=target,
                current=state["active"], nearest=nearest, eta=ticks)


def situation(game, index):
    rows = game["decisions"]
    state = rows[index]["state"]
    cfg = game["features"]["pass_handoff"]
    if state["mode"] != "normal" or not state["active"] or state["ball"][0] > -.15:
        return None
    if any(row["reply"] == "w" for row in rows[max(0, index-12):index]):
        return None
    if cfg["mode"] == "early":
        return opportunity(rows, index, cfg)
    if cfg["mode"] != "receipt":
        raise ValueError(f"Unknown handoff timing {cfg['mode']}")
    if (not index or state["possession"][0] != 1 or rows[index-1]["state"]["possession"][0] != -1):
        return None
    for tick in range(index-1, max(-1, index-25), -1):
        earlier = rows[tick]["state"]
        if (earlier["possession"][0] != -1 or earlier["score"] != state["score"] or earlier["mode"] != "normal"):
            break
        candidate = opportunity(rows, tick, cfg)
        if candidate and candidate["runner"] == state["possession"][1]:
            d = defender_distances(state, xy(state["ball"]), 2)
            nearest = min(d, key=d.get)
            if d[state["active"]] - d[nearest] >= 3 and d[nearest] <= 9:
                return dict(candidate, current=state["active"], nearest=nearest)
            return None


def briefing(game, index):
    from player_context import messages_at
    fact = situation(game, index)
    if not fact:
        return None
    fs = game["features"].copy()
    mode = fs.pop("pass_handoff")["mode"]
    normal = messages_at(dict(game, features=fs), index)[-1]["content"]
    labels = displayed_keys(normal, keys_for(*options(fs)))
    usual = normal.split("preference is ", 1)[1][0] if "preference is " in normal else next(iter(labels))
    if usual == "w":
        return None
    labels["w"] = "request the switch to challenge the receiver"
    text = ("Their forward pass is travelling toward a runner." if mode == "early"
            else "Their runner has just controlled the forward pass.")
    text += " A teammate is at least three metres closer to the receiving point than @. "
    return text + " | ".join(f"{k}={v.replace('_',' ')}" for k,v in sorted(labels.items())), usual, tuple(labels)


def messages(game, index):
    cue = briefing(game, index)
    if cue:
        return [dict(role="system", content=game["features"]["pass_handoff"]["system"]),
                dict(role="user", content=cue[0])]
