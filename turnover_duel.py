"""Recognise a close contest immediately after our team loses control in its own half."""
from math import dist, hypot

from shot_preparation import metres
from tactical_context import direction


def duel(state):
    side, carrier = state["possession"]
    active = state["active"]
    if side != 1 or carrier <= 0 or active <= 0 or state["mode"] != "normal":
        return
    x, y = metres(state["theirs"][carrier])
    if not -50 <= x <= -5 or state["ball"][2] > 1.6:
        return
    me = metres(state["ours"][active])
    gap = dist(me, (x, y))
    helpers = [(dist(metres(pos), (x, y)), shirt) for shirt, (pos, playing) in
               enumerate(zip(state["ours"], state["ours_active"])) if playing and shirt not in (0, active)]
    if not helpers or gap > 6:
        return
    helper_gap, helper = min(helpers)
    if helper_gap + 1 < gap:
        return
    vx, vy = metres(state["theirs_direction"][carrier])
    goal_distance = hypot(54.4 + x, y)
    cover = (x + 3 * vx - 2.5 * (54.4 + x) / goal_distance,
             y + 3 * vy - 2.5 * y / goal_distance)
    return dict(carrier=carrier, active=active, gap=round(gap, 2), helper=helper,
                helper_gap=round(helper_gap, 2), behind=me[0] > x, depth=round(x+54.4, 1),
                cover=direction(cover, me))


def opening(rows, tick):
    state = rows[tick]["state"]
    if state["possession"][0] != 1 or tick == 0 or rows[tick-1]["state"]["possession"][0] == 1:
        return
    for previous in reversed(rows[max(0, tick-20):tick]):
        prior = previous["state"]
        if prior["mode"] != "normal" or prior["score"] != state["score"]:
            return
        if prior["possession"][0] != -1:
            if prior["possession"][0] == 0 and prior["ball"][0] < 0:
                return duel(state)
            return


from defensive_switch import SWITCH_RULES
from phase_controls import keys_for
from sampling_protocol import MENU_SUFFIX

SYSTEM = ("You control the defender marked @. Our goal is on the left. After an own-half turnover near our goal, "
          "a few steps between their carrier and our goal can narrow the shot angle. If their touch exposes the "
          "ball, you can challenge it. Read the relative positions before choosing. " + SWITCH_RULES +
          " Choose one displayed button." + MENU_SUFFIX)
BUTTONS = keys_for(False, True)


def assignment(rows, tick, depth_limit):
    state = rows[tick]["state"]
    geometry = duel(state)
    if not geometry:
        return
    for start in range(tick, max(-1, tick-5), -1):
        previous = rows[start]["state"]
        if (previous["possession"] != state["possession"] or previous["active"] != state["active"]
                or previous["score"] != state["score"] or previous["mode"] != "normal"):
            return
        if start < tick:
            tag = rows[start].get("turnover_cover")
            if tag and rows[start]["reply"] != tag["cover"]:
                return
            if not duel(previous):
                return
        initial = opening(rows, start)
        if initial:
            if initial["depth"] < depth_limit:
                return start, geometry
            return


def cue(rows, tick, original, threshold):
    assigned = assignment(rows, tick, threshold)
    if not assigned:
        return
    start, geometry = assigned
    cover = geometry["cover"]
    if cover == original:
        return
    position = "on the far side of the carrier from our goal" if geometry["behind"] else "level with or goal-side of the carrier"
    text = (f"Turnover {(tick-start)*.1:.1f} s ago. Their #{geometry['carrier']} is {geometry['depth']:.0f} m "
            f"from our goal line. @ #{geometry['active']} is {geometry['gap']:.1f} m from the carrier, {position}. "
            f"Next defender #{geometry['helper']} is {geometry['helper_gap']:.1f} m from the carrier. "
            f"{cover}=move {BUTTONS[cover].replace('_',' ')} across the route to goal | "
            f"{original}={BUTTONS[original].replace('_',' ')}")
    return text, dict(start=start, original=original, cover=cover, carrier=geometry["carrier"])


def messages(game, tick):
    from outlet_pass_intent import pair
    row = game["decisions"][tick]
    text, tag = cue(game["decisions"], tick, row["turnover_cover"]["original"], game["features"]["turnover_cover"]["depth"])
    assert tag == row["turnover_cover"]
    return pair(SYSTEM, text)


def decide(game, tick, choose):
    from outlet_pass_intent import pair
    features = game["features"].copy()
    settings = features.pop("turnover_cover")
    if "outlet_pass_intent" in features:
        from outlet_pass_intent import decide as existing_decision
    elif "contested_sprint" in features:
        from sprint_contested_touch import decide as existing_decision
    else:
        from passing_target_comparison import decide as existing_decision
    key = existing_decision(dict(game, features=features), tick, choose)
    offer = cue(game["decisions"], tick, key, settings["depth"])
    if not offer:
        return key
    text, tag = offer
    game["decisions"][tick]["turnover_cover"] = tag
    return choose(pair(SYSTEM, text))
