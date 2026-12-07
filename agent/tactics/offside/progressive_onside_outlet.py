"""Compare the planned through ball with a shorter onside pass that still advances the attack."""
from math import dist

from moving_offside import projection
from offside_attempt import initial_request
from onside_passing import POWER, margin
from passing_targets import held_key, receiver_on_heading, receivers
from sampling_protocol import MENU_SUFFIX
from tactical_context import KEYS, direction, lane_gap, xy

SYSTEM = ("You control @ and attack right. Choose the route that keeps this attack dangerous. "
          "A player beyond the ball and the second-last opponent in their half must get back onside "
          "before a teammate kicks to them. A shorter pass can play through the same line of pressure. "
          "Read the named receivers and choose one displayed button." + MENU_SUFFIX)


def supporting_lane(rows, i, aim, pitch):
    state = rows[i]["state"]
    origin = pitch[:2]
    shirt, x, y = receiver_on_heading(*pitch, aim, POWER["p"])
    if not shirt or direction((x, y), origin) != aim:
        return None
    progress = (x - origin[0]) * 54.4
    length = dist(origin, (x, y)) * 54.4
    if progress < 2 or not 4 <= length <= 26:
        return None
    if max(margin(state, shirt), projection(state, shirt, 4), projection(state, shirt, 8)) > -1:
        return None
    opponents = [xy(p) for p, on in zip(state["theirs"], state["theirs_active"]) if on]
    space = min(dist((x, y), p) for p in opponents) * 54.4
    lane = lane_gap(origin, (x, y), opponents) * 54.4
    if space < 3 or lane < 1.6:
        return None
    return dict(shirt=shirt, aim=aim, progress=round(progress, 1), distance=round(length, 1),
                lane=round(min(10, lane), 1), space=round(min(10, space), 1))


def offer(rows, i, original):
    if original != "l" or not initial_request(rows, i):
        return None
    s = rows[i]["state"]
    aim = held_key(s)
    if not s["active"] or aim is None:
        return None
    pitch = receivers(s, rows[i-1]["state"] if i else None)
    runner, x, _ = receiver_on_heading(*pitch, aim, POWER["l"])
    if not runner or x <= pitch[0] or s["ours"][runner][0] <= 0:
        return None
    current = margin(s, runner)
    projected = projection(s, runner, 5)
    if max(current, projected) <= 0 or min(current, projected) < -1.5:
        return None
    outlets = []
    for key in KEYS:
        lane = supporting_lane(rows, i, key, pitch)
        if lane and lane["shirt"] != runner:
            outlets.append(lane)
    if not outlets:
        return None
    best = max(outlets, key=lambda a: min(a["progress"], 12) + min(a["lane"], 5)
               + .5 * min(a["space"], 8) + 6 * (a["aim"] == aim))
    button = "p" if best["aim"] == aim else best["aim"]
    route = "play a short pass" if button == "p" else "turn for a short pass"
    phase = "is beyond the offside line" if current > 0 else "is running across the offside line"
    text = (f"The likely long-pass receiver #{runner} {phase}. Supporting #{best['shirt']} is onside "
            f"with an open ground lane and gains {best['progress']:.0f} m toward goal. "
            f"{button}={route} toward #{best['shirt']} | l=play the through ball toward #{runner}")
    return dict(runner=runner, outlet=best, button=button, text=text)


def follow(rows, start, i, key, event, ask):
    if i-start > 3 or event["button"] == "p" or rows[start]["reply"] != event["button"]:
        return key
    aim = event["outlet"]["aim"]
    initial = rows[start]["state"]
    if any(r["reply"] != aim for r in rows[start:i]):
        return key
    if any(r["state"]["active"] != initial["active"] or r["state"]["possession"] != initial["possession"]
           or r["state"]["score"] != initial["score"] or r["state"]["mode"] != "normal"
           for r in rows[start+1:i+1]):
        return key
    s = rows[i]["state"]
    if held_key(s) != aim or key == "p":
        return key
    lane = supporting_lane(rows, i, aim, receivers(s, rows[i-1]["state"]))
    if not lane or lane["shirt"] != event["outlet"]["shirt"]:
        return key
    from player_context import KEY_TO_ACTION
    text = (f"You turned toward onside #{lane['shirt']}. The forward lane is still open. "
            f"p=pass along the ground to #{lane['shirt']} | {key}={KEY_TO_ACTION[key].replace('_', ' ')}")
    return ask(SYSTEM, text)


def follow_message(rows, start, i, key, event):
    """Let Inkling finish the one-tap ground pass it set up, with aim checked each tick."""
    if rows[start]["reply"] != event["button"]:
        return None
    initial = rows[start]["state"]
    for r in rows[start+1:i+1]:
        s = r["state"]
        if (s["active"] != initial["active"] or s["possession"] != initial["possession"]
                or s["mode"] != "normal" or s["score"] != initial["score"]):
            return None
    aim = event["outlet"]["aim"]
    shirt = event["outlet"]["shirt"]
    s = rows[i]["state"]
    if max(margin(s, shirt), projection(s, shirt, 3)) > -.25:
        return None
    past = [r["reply"] for r in rows[start:i]]
    if "p" not in past:
        if i != start+1 or past != [aim] or held_key(s) != aim:
            return None
        wanted = "p"
        instruction = f"You turned toward onside #{shirt}. Tap the short pass while this heading is set."
        description = f"tap a short pass to #{shirt}"
    else:
        pos = past.index("p")
        if past.count("p") != 1 or any(k not in (aim, "5", "r") for k in past[pos+1:]):
            return None
        if key == aim or (held_key(s) == aim and key in ("5", "r")):
            return None
        wanted = aim
        instruction = f"The short pass to #{shirt} is pending. Keep the aim on that teammate through ball contact."
        description = f"keep aiming at onside #{shirt}"
    if key == wanted:
        return None
    from player_context import KEY_TO_ACTION
    return instruction + f" {wanted}={description} | {key}={KEY_TO_ACTION[key].replace('_', ' ')}"


def keep_pass_aim(rows, start, i, key, event, ask):
    text = follow_message(rows, start, i, key, event)
    return ask(SYSTEM, text) if text else key


def tap_offer(rows, i, key):
    event = offer(rows, i, key)
    if not event or event["button"] == "p":
        return event
    from player_context import KEY_TO_ACTION
    outlet = event["outlet"]
    heading = KEY_TO_ACTION[outlet["aim"]].replace("_"," ")
    prefix = event["text"].split(f" {event['button']}=", 1)[0]
    text = (prefix + f" p=start the short ground pass now, then aim {heading} toward #{outlet['shirt']} "
            f"| l=play the through ball toward #{event['runner']}")
    return dict(event, button="p", text=text)


def read(rows, i, key, tap_first=False, lead_cushion=None):
    if lead_cushion is not None:
        us, them = rows[i]["state"]["score"]
        if us - them < lead_cushion:
            return None, None
    for start in range(i-1, max(-1, i-9), -1):
        info = rows[start].get("outlet_check", {})
        if "opened" in info:
            event = info["opened"]
            if rows[start]["reply"] == event["button"]:
                s, initial = rows[i]["state"], rows[start]["state"]
                if (s["active"], s["possession"], s["score"], s["mode"]) == (
                        initial["active"], initial["possession"], initial["score"], "normal"):
                    text = follow_message(rows, start, i, key, event)
                    return (text, dict(follows=start, original=key)) if text else (None, None)
            break
    event = tap_offer(rows, i, key) if tap_first else offer(rows, i, key)
    return (event["text"], dict(opened=event, original=key)) if event else (None, None)


def messages(game, i):
    rows = game["decisions"]
    flag = rows[i].get("outlet_check")
    if flag:
        cfg = game["features"]["progressive_onside_outlet"]
        text, expected = read(rows, i, flag["original"], cfg.get("tap_first", False), cfg.get("lead_cushion"))
        assert expected == flag
        return [dict(role="system", content=game["features"]["progressive_onside_outlet"]["system"]),
                dict(role="user", content=text)]


def decide(game, i, choose):
    from protect_lead_pass import decide as ordinary
    features = game["features"].copy()
    cfg = features.pop("progressive_onside_outlet")
    key = ordinary(dict(game, features=features), i, choose)
    text, flag = read(game["decisions"], i, key, cfg.get("tap_first", False), cfg.get("lead_cushion"))
    if flag:
        game["decisions"][i]["outlet_check"] = flag
        return choose([dict(role="system", content=cfg["system"]), dict(role="user", content=text)])
    return key
