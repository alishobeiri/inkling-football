"""Compare the first ground pass with taking a touch to face an onside outlet."""
from math import dist

from offside_attempt import initial_request
from pass_release_routes import route
from passing_targets import held_key
from pending_outlet_read import receiver
from player_context import KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT
from shot_preparation import metres

SYSTEM = ("You control @ in our half and attack right. Anticipate which player a ground pass will reach. "
          "A defender near the passing lane can intercept even when the target has room. Compare passing now "
          "with spending one touch to turn. When you turn, look again before kicking." + MENU_SUFFIX)


def offer(rows, tick, original, model, previous=None):
    state = rows[tick]["state"]
    shirt = state["active"]
    if state["mode"] != "normal" or not shirt or state["possession"] != [0, shirt] or state["ball"][0] >= 0:
        return
    heading = held_key(state)
    if not heading:
        return
    if previous:
        if (tick != previous["launch"] + 1 or shirt != previous["shirt"]
                or state["score"] != previous["score"] or heading != previous["turn"] or original == "p"):
            return
        outlet = route(state, heading, "p")
        if not outlet or outlet["shirt"] != previous["receiver"] or outlet["offside"]:
            return
        text = (f"@ #{shirt} turned to face a possible ground pass toward {receiver(outlet)}. "
                f"p=pass on this heading | {original}={KEY_TO_ACTION[original].replace('_', ' ')}")
        return text, dict(original=original, options=["p", original])
    if original != "p" or not initial_request(rows, tick):
        return
    current = route(state, heading, "p")
    if not current or (current["lane"] >= 2 and current["room"] >= 2 and not current["offside"]):
        return
    body = metres(state["ours"][shirt])
    pressure = min(dist(body, metres(p)) for p, on in zip(state["theirs"], state["theirs_active"]) if on)
    if pressure < 2:
        return
    options = []
    for direction in UNIT:
        if direction == heading:
            continue
        other = route(state, direction, "p")
        if (other and other["shirt"] not in (0, current["shirt"]) and not other["offside"]
                and other["gain"] >= -12 and other["lane"] >= max(2, current["lane"] + 1)
                and other["room"] >= 3):
            options.append((min(6, other["lane"]) + .35 * min(8, other["room"])
                            + .05 * min(20, other["gain"]), direction, other))
    if not options:
        return
    _, turn, outlet = max(options, key=lambda option: option[0])
    buttons = [f"p=pass now toward {receiver(current)}",
               f"{turn}=turn {KEY_TO_ACTION[turn].replace('_', ' ')} toward {receiver(outlet)}; reassess next touch"]
    if (shirt + state["steps_left"]) % 2:
        buttons.reverse()
    text = f"@ #{shirt} has the ball. Closest opponent {pressure:.1f} m. Possible ground-pass routes. " + " | ".join(buttons)
    return text, dict(original=original, options=["p", turn], receiver=outlet["shirt"], turn=turn,
                      original_receiver=current["shirt"], launch=tick, shirt=shirt, score=state["score"])


def consider(rows, tick, key):
    previous = rows[tick - 1] if tick else {}
    prior = previous.get("first_ground_pass_aim", {})
    if "turn" in prior and previous.get("reply") == prior["turn"]:
        return offer(rows, tick, key, None, prior)
    return offer(rows, tick, key, None)
