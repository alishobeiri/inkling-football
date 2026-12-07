"""Keep an intended ground-pass direction available while its contact is still pending."""
from math import dist

from moving_offside import projection
from offside_attempt import initial_request
from onside_passing import POWER, margin
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from short_pass_projection import UNIT, projected, ranked_receivers
from shot_preparation import metres


def near_passer(state, passer):
    return (state["active"] == passer and state["mode"] == "normal"
            and state["possession"] in ([0, passer], [-1, -1])
            and state["ball"][2] <= .8
            and dist(metres(state["ball"]), metres(state["ours"][passer])) <= 2.6)


def direction_choice(rows, i, key, mode):
    if key not in UNIT and key != "5":
        return
    current = rows[i]["state"]
    passer = current["active"]
    if current["ball"][0] > .05 or sum(current["theirs_active"]) < 2 or not near_passer(current, passer):
        return
    for j in range(i - 1, max(-1, i - 16), -1):
        row = rows[j]
        s = row["state"]
        if s["score"] != current["score"] or not near_passer(s, passer):
            return
        button = row["reply"]
        if button in ("p", "l"):
            break
        if button not in UNIT and button != "5":
            return
    else:
        return
    if j < 1 or s["ball"][0] >= 0 or not initial_request(rows, j):
        return
    aim = held_key(s)
    if aim is None or key == aim:
        return
    previous = rows[j - 1]
    named = previous.get("target_comparison", {}).get("options", {}).get(aim)
    if previous["reply"] != aim or button != "p":
        named = None
    if named is None and mode == "named":
        return
    # Once Inkling intentionally chose another direction at this prompt, respect it.
    for r in rows[j+1:i]:
        if r["reply"] not in (aim, "5"):
            return
    if named is None:
        ranked = ranked_receivers(s, aim, 6, 54.4 * POWER[button])
        if not ranked:
            return
        named = ranked[0][1]
    if not current["ours_active"][named] or max(margin(current, named), projection(current, named, 4)) > -.4:
        return
    point = projected(current, "ours", named, 4)
    origin = metres(current["ball"])
    length = dist(origin, point)
    if not 3 <= length <= 45:
        return
    ux, uy = UNIT[aim]
    if ((point[0]-origin[0])*ux + (point[1]-origin[1])*uy)/length < .65:
        return
    opponents = [projected(current, "theirs", n, 4) for n, on in enumerate(current["theirs_active"]) if on]
    room = min(dist(point, opponent) for opponent in opponents)
    dx, dy = point[0]-origin[0], point[1]-origin[1]
    def distance_to_lane(defender):
        fraction = ((defender[0]-origin[0])*dx + (defender[1]-origin[1])*dy) / length**2
        along = min(1, max(0, fraction))
        return dist(defender, (origin[0]+along*dx, origin[1]+along*dy))
    lane = min(distance_to_lane(defender) for defender in opponents)
    text = (f"@ #{passer} requested a ground pass {(i-j)/10:.1f} s ago. The ball is still within "
            f"{dist(origin,metres(current['ours'][passer])):.1f} m. The direction at contact affects who receives. "
            f"Original aim points toward #{named}. Closest defender is projected {room:.0f} m from the receiver and {lane:.0f} m from the lane. "
            f"{aim}=keep that aim | {key}={KEY_TO_ACTION[key].replace('_',' ')}")
    return text, dict(original=key, request=j, receiver=named)
