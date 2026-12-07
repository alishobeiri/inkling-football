"""Identify the likely long free-kick receiver and offer the nearest marker a goal-side run."""
from math import dist, hypot

from passing_targets import held_key
from phase_controls import keys_for
from restart_switch_choice import estimate, release
from sampling_protocol import DELIBERATION, MENU_SUFFIX
from short_pass_projection import projected
from shot_preparation import metres
from tactical_context import direction


SYSTEM = ("You control one outfielder, marked @. Our goal is on the left. Their long free kick "
          "is aimed at a runner. Read the runner's movement and the cover behind you. When a "
          "teammate can play the ball, protect the runner's route to goal. When you can take it "
          "first, play the ball. " + DELIBERATION + MENU_SUFFIX)
LABELS = keys_for(False, True)


def intended(rows, start, flight):
    setup = rows[start-1]["state"]
    taker = min((n for n, on in enumerate(setup["theirs_active"]) if on),
                key=lambda n: dist(metres(setup["theirs"][n]), metres(setup["ball"])))
    players = {n: metres(p) for n, p in enumerate(setup["theirs"])
               if n and n != taker and setup["theirs_active"][n]}
    if not players:
        return None
    # The CPU aims a high free kick at a teammate near our goal, with variable lateral aim.
    # When the two extreme aim points disagree, use the observed flight as a tiebreaker.
    candidates = {min(players, key=lambda n: dist(pos, players[n]))
                  for pos in ((-54.4, -10), (-54.4, 0), (-54.4, 10))}
    point, _ = estimate(rows, start, flight)
    return min(candidates, key=lambda n: (dist(players[n], point), n))


def delivery(rows, i):
    s = rows[i]["state"]
    if s["possession"][0] >= 0 or not s["active"] or s["mode"] != "normal":
        return
    for j in range(i, max(0, i-31), -1):
        prev = rows[j-1]["state"]
        if prev["mode"] != "normal":
            if release(rows, j) and rows[j]["state"]["ball_direction"][2] > .4:
                return j
            return
        if prev["possession"][0] >= 0 or prev["score"] != s["score"]:
            return


def choice(rows, i, key, cfg):
    start = delivery(rows, i)
    if start is None:
        return
    s = rows[i]["state"]
    shirt = s["active"]
    runner = intended(rows, start, cfg["flight"])
    if runner is None or not s["theirs_active"][runner]:
        return
    x, y = projected(s, "theirs", runner, 4)
    goal_gap = hypot(x+54.4, y)
    if not 7 < goal_gap < 45:
        return
    ux, uy = (-54.4-x)/goal_gap, -y/goal_gap
    depth = cfg["depth_m"]
    mark = (x+depth*ux, y+depth*uy)
    pos = projected(s, "ours", shirt, 2)
    gap = dist(pos, mark)
    helpers = [(dist(projected(s, "ours", n, 2), mark), n)
               for n,on in enumerate(s["ours_active"]) if n and n!=shirt and on]
    if not helpers:
        return
    help_gap, helper = min(helpers)
    if gap > 16 or (help_gap < 4 and help_gap+2 < gap):
        return
    if gap < 1.3:
        move = "x" if held_key(s) else "5"
        label = "hold the goal-side position"
    else:
        move = direction(mark, pos)
        if move == held_key(s):
            if key in (move, "5", "r") or gap < 3:
                return
            move = "5"
            label = "continue the goal-side run"
        else:
            label = LABELS[move].replace("_"," ") + " to cover the receiver"
    if move == key or (dist(metres(s["ball"]), pos) < 3 and key in ("h","l","s","p")):
        return
    opts = [f"{move}={label}",f"{key}={LABELS[key].replace('_',' ')}"]
    if (s["steps_left"]+shirt)%2:
        opts.reverse()
    ahead = (pos[0]-x)*ux+(pos[1]-y)*uy
    location = "goal-side" if ahead>=0 else "behind the runner"
    text = (f"The likely receiver is their #{runner}. @ #{shirt} is {abs(ahead):.0f} m {location} "
            f"along the line to our goal. A spot {depth:g} m goal-side of the runner is "
            f"{gap:.0f} m from you and {help_gap:.0f} m from teammate #{helper}. ")
    return text+" | ".join(opts), dict(restart_mark="start", runner=runner, move=move, original=key)
