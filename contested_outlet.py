"""Offer a first-time outlet when our defender and an attacker can both touch the ball."""
from math import dist, hypot

from onside_passing import margin
from passing_targets import held_key, receivers, receiver_on_heading
from protected_pass import support, turn
from sampling_protocol import MENU_SUFFIX
from tactical_context import KEYS, direction, lane_gap, xy

M = 54.4
SYSTEM = ("We defend the left goal. @ and an attacker are contesting the next touch in our half. "
          "Choose whether to play the ball first time or control it. Keep a pass aimed at the chosen "
          "teammate until foot contact. An emergency clearance can be directed toward the touchline. "
          "Choose one displayed button." + MENU_SUFFIX)

def contested(rows, i):
    s = rows[i]["state"]
    n = s["active"]
    if (n <= 0 or s["mode"] != "normal" or s["possession"] not in ([-1, -1], [0, n])
            or s["ball"][0] >= -.23 or s["ball"][2] > 1.5):
        return False
    ball = xy(s["ball"])
    if dist(xy(s["ours"][n]), ball) * M > 2.15:
        return False
    if min(dist(xy(q), ball) for q, on in zip(s["theirs"], s["theirs_active"]) if on) * M > 2.6:
        return False
    for j in range(i-1, max(-1, i-25), -1):
        z = rows[j]["state"]
        if z["mode"] != "normal" or z["score"] != s["score"]:
            return False
        if z["possession"][0] == 1:
            return True
        if z["possession"][0] == 0:
            return i - j >= 7
    return i >= 24

def first(rows, i):
    if not contested(rows, i):
        return False
    s = rows[i]["state"]
    for j in range(i-1, max(-1, i-16), -1):
        z = rows[j]["state"]
        if z["active"] != s["active"] or z["score"] != s["score"] or z["mode"] != "normal":
            break
        if z["possession"][0] == 1:
            break
        if contested(rows, j):
            return False
    return True

def plan(rows, i, mode):
    s = rows[i]["state"]
    if mode == "short":
        route = support(s, rows[i-1]["state"] if i else None)
        if route and route[2] and margin(s, route[2]) <= -1:
            return "p", route[1], route[2]
        pitch = receivers(s, rows[i-1]["state"] if i else None)
        origin = pitch[:2]
        opponents = [xy(q) for q, on in zip(s["theirs"], s["theirs_active"]) if on]
        choices = []
        for key, power, max_length in (("p", .16, 26), ("l", .38, 43)):
            for aim in KEYS:
                shirt, x, y = receiver_on_heading(*pitch, aim, power)
                end = x, y
                distance = M * dist(origin, end)
                if (not shirt or not 5 <= distance <= max_length or direction(end, origin) != aim
                        or margin(s, shirt) > -1 or x < origin[0] - .12):
                    continue
                # At the passer there is already a challenger. Assess the lane beyond that duel.
                part = 2.5 / distance
                entry = tuple(a + part*(b-a) for a,b in zip(origin,end))
                lane = M * lane_gap(entry, end, opponents)
                room = M * min(dist(end,q) for q in opponents)
                if lane < 2.3 or room < 4:
                    continue
                value = min(lane,8) + min(room,8)*.6 - distance*.12 + (aim == held_key(s))
                choices.append((value,key,aim,shirt))
        return max(choices)[1:] if choices else None
    if mode == "wide":
        return "s", ("3" if s["ball"][1] >= 0 else "9"), None
    if mode == "protect":
        aim = turn(s)
        return ("d", aim, None) if aim else None
    raise ValueError(mode)

def enabled(rows, i, when):
    if not first(rows, i):
        return False
    if when == "always":
        return True
    from contact_risk import conditions
    return conditions(rows[i]["state"])[when]

def intervention(rows, i, mode, when="always"):
    s = rows[i]["state"]
    n = s["active"]
    if n <= 0 or s["mode"] != "normal" or s["ball"][0] > -.05:
        return None
    if enabled(rows, i, when):
        target = plan(rows, i, mode)
        if not target:
            return None
        key, aim, shirt = target
        if mode == "protect":
            if "dribble" in s["sticky"]:
                return None
            effect = "push the ball ahead while sprinting" if "sprint" in s["sticky"] else "use close control"
            text = f"d={effect} | {aim}=take a touch toward space"
            return "A challenger can reach this ball at the same time as you. " + text, (key, aim)
        if mode == "short":
            label = f"{key}=try a first-time ground pass toward supporting #{shirt}"
        else:
            label = "s=try a first-time clearance upfield and wide"
        return "A challenger is arriving with you. " + label + " | 5=wait for control", (key, "5")

    if s["possession"] not in ([-1, -1], [0, n]) or dist(xy(s["ours"][n]), xy(s["ball"]))*M > 3.2:
        return None
    for j in range(i-1, max(-1, i-11), -1):
        old = rows[j]["state"]
        after = rows[j+1]["state"]
        if (old["active"] != n or old["mode"] != "normal" or old["score"] != s["score"]
                or old["possession"] not in ([-1, -1], [0, n])):
            break
        speed = xy(after["ball_direction"])
        if hypot(*speed)*M > .85 and dist(speed, xy(old["ball_direction"]))*M > .5:
            break
        if not enabled(rows, j, when):
            continue
        target = plan(rows, j, mode)
        if target is None or rows[j].get("reply") != target[0]:
            break
        _, aim, shirt = target
        if mode == "protect":
            if i-j > 3:return None
            label = f"{aim}=carry away from the challenger"
        elif mode == "short":
            if not s["ours_active"][shirt] or margin(s, shirt) > 0:return None
            label = f"{aim}=aim the ground pass at #{shirt}"
        else:
            label = f"{aim}=aim the clearance diagonally toward the touchline"
        return "The ball is still in reach. " + label + " | 5=keep the current heading", (aim, "5")
    return None

def messages(game, i):
    config = game["features"]["contested_outlet"]
    cue = intervention(game["decisions"], i, config["mode"], config.get("when","always"))
    if cue is not None:
        return [dict(role="system", content=SYSTEM), dict(role="user", content=cue[0])]
