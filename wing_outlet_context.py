"""Offer a carrying lane and an onside supporting player when protecting a lead out wide."""
from math import dist
from pathlib import Path

from match_store import digest
from onside_passing import POWER, margin
from outlet_pass_intent import pair
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT, projected, ranked_receivers
from shot_preparation import M, metres


SYSTEM = ("You control @ and attack right. You have a second-half lead and a clean sheet. Keep the ball if the route "
          "to goal is blocked. Carry toward their corner if there is space. Turn back toward support if the defender "
          "closes the lane. Finish or cross if a teammate can get there cleanly. A direction stays held; a short pass "
          "uses your heading at contact. Choose one displayed native button for this tick." + MENU_SUFFIX)


def runtime():
    return {n: digest(Path(__file__).with_name(n + ".py").read_text())
            for n in ("wing_outlet_context", "onside_passing", "short_pass_projection", "passing_targets", "shot_preparation")}


def clearance(start, end, opponents):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_sq = max(.01, dx * dx + dy * dy)
    def distance_to_segment(p):
        t = max(0., min(1., ((p[0] - start[0]) * dx + (p[1] - start[1]) * dy) / length_sq))
        return dist(p, (start[0] + t * dx, start[1] + t * dy))
    return min(map(distance_to_segment, opponents))


def menu(s, usual):
    n = s["active"]
    ball = metres(s["ball"])
    if (s["steps_left"] > 1500 or s["score"][0] <= 0 or s["score"][1] != 0 or s["mode"] != "normal"
            or not n or s["possession"] != [0, n] or ball[0] < 5 or abs(ball[1]) < 10):
        return None
    opponents = [projected(s, "theirs", j, 4) for j, active in enumerate(s["theirs_active"]) if active]
    heading = held_key(s)
    labels = {usual: KEY_TO_ACTION.get(usual, usual).replace("_", " ")}
    wing = 1 if ball[1] > 0 else -1
    carries = []
    for k in ("6", "3", "9"):
        ux, uy = UNIT[k]
        end = (ball[0] + ux * 5, ball[1] + uy * 5)
        if end[0] >= M - .6 or abs(end[1]) >= 34.5:
            continue
        space = min(dist(p, end) for p in opponents)
        lane = clearance(ball, end, opponents)
        carries.append((min(lane + 1, space) + .07 * wing * end[1], k, space))
    if carries:
        _, k, space = max(carries)
        labels[k] = f"carry {KEY_TO_ACTION[k].replace('_',' ')}, nearest marker {space:.0f} m from the point 5 m ahead"
    support = []
    for k in UNIT:
        ranked = ranked_receivers(s, k, 4, M * POWER["p"])
        if not ranked:
            continue
        _, receiver, _ = ranked[0]
        if not receiver or margin(s, receiver) > -.4:
            continue
        target = projected(s, "ours", receiver, 5)
        length = dist(ball, target)
        if not (4 <= length <= 23 and target[0] <= ball[0] + 3):
            continue
        lane = clearance(ball, target, opponents)
        space = min(dist(p, target) for p in opponents)
        if lane >= 1.4 and space >= 2:
            score = min(lane, 5) + .35 * min(space, 7) - .03 * length + .4 * (heading == k)
            support.append((score, k, receiver, lane, space))
    if support:
        _, k, receiver, lane, space = max(support)
        button = "p" if k == heading else k
        label = "short ground pass" if button == "p" else "face " + KEY_TO_ACTION[k].replace("_", " ") + " for a short pass"
        labels[button] = f"{label}, likely #{receiver}, nearest marker {space:.0f} m from receiver and {lane:.0f} m from lane"
    if len(labels) < 2:
        return None
    room = min(dist(ball, p) for p in opponents)
    text = (f'Winning {s["score"][0]}–0 with {s["steps_left"]*90/3000:.0f} match minutes left. @ #{n} has the ball '
            f'{M-ball[0]:.0f} m from their goal line and {max(0,35-abs(ball[1])):.0f} m from the near touchline. '
            f'Closest projected marker {room:.0f} m. Heading {KEY_TO_ACTION[heading].replace("_"," ") if heading else "none"}; '
            f'sprint {"on" if "sprint" in s["sticky"] else "off"}. ' + " | ".join(f"{k}={labels[k]}" for k in sorted(labels)))
    return text, labels


def reconsider(game, index, usual, choose):
    row = game["decisions"][index]
    tick = 3001 - row["state"]["steps_left"]
    if tick < game.get("next_wing_outlet", 0):
        return usual
    offered = menu(row["state"], usual)
    if not offered:
        return usual
    text, labels = offered
    selected = choose(pair(SYSTEM, text))
    if selected not in labels:
        raise ValueError("Unlisted wing outlet")
    game["next_wing_outlet"] = tick + (3 if "for a short pass" in labels[selected] else 8)
    row["wing_outlet"] = dict(original=usual, observation=text)
    return selected
