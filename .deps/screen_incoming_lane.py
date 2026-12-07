"""Offer a reachable shooting-lane block to the already-controlled defender."""
from math import dist, hypot

from crowded_regain import MOVEMENT, probability
from incoming_central_pass import candidates, cover
from lead_reception import ahead, dot, unit
from passing_targets import held_key
from shot_preparation import metres
from short_pass_projection import UNIT
from tactical_context import direction


def read_lane(rows, i, key, model, previous=None):
    s = rows[i]["state"]
    shirt = s["active"]
    if (not i or key not in MOVEMENT or shirt <= 0 or s["mode"] != "normal" or
            s["score"][1] or s["possession"][0] != -1):
        return
    if previous is None:
        opts = candidates(rows[i-1]["state"], s)
        if not opts:
            return
        chance, receiver = max(((probability(o["x"], model["weights"]), o) for o in opts), key=lambda pair: pair[0])
        if chance < model["cut"]:
            return
        n = receiver["shirt"]
        remaining = receiver["t"]
        meet = receiver["meet"]
        launch = i
    else:
        remaining = previous["arrival"]-i
        n, launch = previous["receiver"], previous["launch"]
        if remaining <= 0 or i-launch > 6 or shirt != previous["shirt"]:
            return
        meet = ahead(metres(s["ball"]), metres(s["ball_direction"]), remaining*(1-.013*remaining))
    if meet[0] > -20.672 or abs(meet[1]) > 16 or cover(s, n)["screen"]:
        return
    pos = metres(s["ours"][shirt])
    v = metres(s["ours_direction"][shirt])
    axis = unit(-54.4-meet[0], -meet[1])
    # Keep the defender at his current depth when he can cover the line from there.
    depth = min(max(1.5, dist(meet, (-54.4,0))-2), max(2, dot((pos[0]-meet[0],pos[1]-meet[1]),axis)))
    block = ahead(meet, axis, depth)
    if dist(pos, block) > 2+.82*remaining:
        return
    alt = direction(block, pos)
    if alt == key or alt not in UNIT:
        return
    def projection(button):
        heading = button if button in UNIT else None if button=="x" else held_key(s)
        d = UNIT.get(heading, (0,0))
        sprint = button=="r" or ("sprint" in s["sticky"] and button!="R")
        speed = min(.86 if sprint else .62, max(.32, hypot(*v)+.14))
        t = min(remaining,6)
        coast = min(t,2)
        end = ahead(ahead(pos, v, coast*.5), d, speed*(t-coast*.5))
        return dist(end,block),dist(end,meet)
    planned, changed = projection(key),projection(alt)
    if planned[0]-changed[0] < .5:
        return
    options = [(key,planned,"planned"),(alt,changed,"cover the goal lane")]
    if (s["steps_left"]+shirt)%2:
        options.reverse()
    text = (f"You control @ #{shirt}. Our goal is left. Their #{n} may receive centrally in "
            f"{remaining/10:.1f} s, {54.4+meet[0]:.0f} m from our goal line. The shooting lane is open. "
            f"@ can block at his own depth, {dist(pos,block):.1f} m away. "
            f"If the ball can be won directly, weigh that against dropping into the lane. "
            + " | ".join(f"{button}={MOVEMENT[button]}, {role}, projected {z[0]:.1f} m from block and "
                          f"{z[1]:.1f} m from reception" for button,z,role in options))
    return text,dict(original=key, alternative=alt, kind="screen", receiver=n, shirt=shirt, launch=launch,
                     arrival=i+remaining, options=[key,alt])
