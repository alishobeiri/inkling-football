"""Offer the controlled player one chance to turn before a likely interception of our ball."""
from math import dist

from concession_risk import messages as ranked
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from tactical_context import direction, xy
from turnover_steps import VECTORS, component

GUIDE = ("You control @ and our goal is left. Our pass or loose touch looks likely to reach an opponent. "
         "You can change direction before they take possession. If a teammate is better placed to challenge, "
         "recover between the receiver and goal. The game carries your direction through sprint and idle. "
         "Choose one listed button.")


def incoming(state):
    ball = xy(state["ball"])
    if state["ball"][2] > 1.15 or state["ball_direction"][2] > .16:
        return None
    bx, by = ball
    dx, dy = xy(state["ball_direction"])
    target = bx + 2*dx, by + 2*dy

    def contenders(team):
        for n, (p, v, active) in enumerate(zip(state[team], state[team+"_direction"], state[team+"_active"])):
            if active:
                x, y = xy(p)
                u, w = xy(v)
                yield dist((x + 2*u, y + 2*w), target)*54.4, n

    them, receiver = min(contenders("theirs"))
    if receiver == 0 or them > 2:
        return None
    us, closest = min(contenders("ours"))
    if us < them + 1.5:
        return None
    return target, closest


def opening(rows, i):
    state = rows[i]["state"]
    n = state["active"]
    if not n or state["mode"] != "normal" or state["possession"][0] != -1:
        return None
    me = xy(state["ours"][n])
    if not 3 <= dist(me, xy(state["ball"]))*54.4 <= 25:
        return None
    race = incoming(state)
    if race is None:
        return None
    # Act only at the first clear forecast in this loose spell, even if control changes shirt.
    for j in range(i-1, max(-1, i-46), -1):
        past = rows[j]["state"]
        if past["score"] != state["score"] or past["mode"] != "normal":
            return None
        if past["possession"][0] != -1:
            return race if past["possession"][0] == 0 else None
        if incoming(past) is not None:
            return None
    return None


def race_features(state):
    ball = xy(state["ball"])
    motion = xy(state["ball_direction"])
    values = [state["ball"][2], state["ball_direction"][2], dist((0, 0), motion)*54.4]
    for ticks in (0, 2, 4, 6):
        spot = (ball[0] + ticks*motion[0], ball[1] + ticks*motion[1])
        for team in ("theirs", "ours"):
            offsets = []
            for p, v, active in zip(state[team], state[team+"_direction"], state[team+"_active"]):
                if active:
                    x, y = xy(p)
                    u, w = xy(v)
                    offsets.append(dist((x + ticks*u, y + ticks*w), spot)*54.4)
            values.extend(sorted(offsets)[:2])
    return values


def forecast_accepts(state, model):
    z = model["bias"] + sum(w*v for w, v in zip(model["weights"], race_features(state), strict=True))
    return z >= model["minimum_logit"]


def briefing(game, i):
    rows = game["decisions"]
    race = opening(rows, i)
    if race is None:
        return None
    spot, closest = race
    state = rows[i]["state"]
    cfg = game["features"]["anticipate_loss"]
    if "forecast" in cfg and not forecast_accepts(state, cfg["forecast"]):
        return None
    n = state["active"]
    me = xy(state["ours"][n])
    held = held_key(state)
    base = ranked(game, i)[-1]["content"].split("preference is ")[1][0]
    heading = base if base in VECTORS else held if base in ("5", "r", "R") else None
    if heading is None or component(VECTORS[heading], me, spot) >= -.25:
        return None
    if cfg["approach"] == "brake":
        if held is None or component(VECTORS[held], me, spot) >= -.25:
            return None
        key, purpose = "x", "release your attacking direction"
    else:
        mark = spot
        purpose = "turn toward their expected first touch"
        if n != closest or dist(me, spot)*54.4 > 7:
            bx, by = spot
            fraction = min(1., max(.065, min(.30, bx-me[0]))/max(.001, dist(spot, (-1., 0.))))
            mark = bx - (1.+bx)*fraction, by*(1.-fraction)
            purpose = "recover inside their expected first touch"
        key = direction(mark, me)
        if key not in VECTORS or key == held:
            return None
    if key == base:
        return None
    base_name = KEY_TO_ACTION[base].replace("_", " ")
    key_name = KEY_TO_ACTION[key].replace("_", " ")
    text = (f"Ball loose after our touch. Their player is first to the projected ball. "
            f"{base}={base_name}, continuing away | {key}={key_name}, {purpose}")
    return text, (base, key)


def messages(game, i):
    cue = briefing(game, i)
    if cue:
        return [dict(role="system", content=game["features"]["anticipate_loss"]["system"]),
                dict(role="user", content=cue[0])]
