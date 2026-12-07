"""Describe reachable balls, defensive cover, shooting angles, and passing lanes from the current observation."""
from math import atan2, cos, floor, hypot, pi, sin

# Raw GRF y uses a different scale to x. Compare movement angles in physical pitch space.
Y_SCALE = 83.6 / 54.4
KEYS = "63214789"


def xy(point):
    return point[0], point[1] * Y_SCALE


def direction(point, origin):
    dx, dy = point[0] - origin[0], point[1] - origin[1]
    if hypot(dx, dy) < .003:
        return "5"
    return KEYS[floor(atan2(dy, dx) / (pi / 4) + .5) % 8]


def action_prompt(tactics):
    return ("Play the active footballer @ in 11v11. Attack right and defend the left goal. "
            "Reply with one action key. Directions on the pitch are keypad directions: "
            "7=up-left 8=up 9=up-right, 4=left 5=idle 6=right, 1=down-left 2=down 3=down-right. "
            "p=short pass, l=long pass, h=lofted pass, s=shoot, t=slide tackle, r=sprint, R=release sprint, "
            "d=dribble, D=release dribble, x=release movement. Movement, sprint and dribble stay held. "
            "A pass selects a teammate along the held direction.\n" + tactics)


def lane_gap(start, end, opponents):
    dx, dy = end[0]-start[0], end[1]-start[1]
    length2 = dx*dx + dy*dy
    if length2 < .00001:
        return 0
    # Ignore pressure behind the passer, measure the passing lane and the receiver together.
    gap = 2
    for x, y in opponents:
        t = ((x-start[0])*dx + (y-start[1])*dy) / length2
        if .07 <= t <= 1.25:
            t = min(t, 1)
            gap = min(gap, hypot(x-start[0]-t*dx, y-start[1]-t*dy))
    return gap


def report(state):
    from player_context import ACTION_KEYS, ACTIONS
    active = state["active"]
    team, player = state["possession"]
    ball = xy(state["ball"])
    ball_v = xy(state["ball_direction"])
    ours = [xy(p) for p in state["ours"]]
    opponents = [xy(p) for p, on in zip(state["theirs"], state["theirs_active"]) if on]
    me = ours[active]
    held = next((k for k, a in zip(ACTION_KEYS[1:9], ACTIONS[1:9]) if a in state["sticky"]), "none")
    sprint = "on" if "sprint" in state["sticky"] else "off"
    mode = state["mode"]
    if mode != "normal":
        us = min(hypot(x-ball[0], y-ball[1]) for x,y in ours)
        them = min((hypot(x-ball[0], y-ball[1]) for x,y in opponents), default=2)
        ours_restart = team == 0 or (team == -1 and us <= them)
        if ours_restart:
            return f"Our {mode}. Attacking goal to the right."
    if team == 1 or team == -1:
        gap = hypot(ball[0]-me[0], ball[1]-me[1])
        if team == 1:
            ball_v = xy(state["theirs_direction"][player])
        lead = min(14, max(2, int(gap/.014)))
        target = (max(-.98, min(.98, ball[0]+lead*ball_v[0])),
                  max(-.63, min(.63, ball[1]+lead*ball_v[1])))
        aim = direction(target, me)
        if team == -1:
            return f"Loose ball. Interception bearing {aim}. Distance {'far' if gap > .13 else 'near'}. Sprint {sprint}."
        # A defender can cover the shooting route as an alternative to chasing from behind.
        cover = (max(-.96, target[0]-.11), target[1]*.85)
        return (f"Their carrier. Interception bearing {aim}. Goal-side cover bearing {direction(cover, me)}. "
                f"@ {'is goal-side' if me[0] <= ball[0] else 'is chasing from behind'}. "
                f"Ball {'within tackle reach' if gap < .035 else 'near' if gap < .13 else 'far'}. Sprint {sprint}.")
    if player != active:
        target = (min(.89, ball[0]+.18), -.15 if ball[1] > 0 else .15)
        return f"Teammate carries. Open support area bearing {direction(target, me)}."
    end = (1, 0)
    pressure = min((hypot(x-me[0],y-me[1]) for x,y in opponents), default=2)
    goal_dist = hypot(1-me[0], me[1])
    keeper = xy(state["theirs"][0])
    shot = ("in close shooting range" if goal_dist < .28 and abs(me[1]) < .24 else
            "keeper off line" if goal_dist < .5 and keeper[0] < .79 and abs(me[1]) < .22 else "far or wide")
    # Test reachable advance lanes and keep the one offering both space and progress toward goal.
    choices = []
    for i, key in enumerate(KEYS):
        dx, dy = cos(i*pi/4), sin(i*pi/4)
        tip = me[0] + .11*dx, me[1] + .11*dy
        if abs(tip[0]) > .99 or abs(tip[1]) > .626:
            continue
        room = min(.14, lane_gap(me, tip, opponents))
        progress = goal_dist - hypot(end[0]-tip[0], end[1]-tip[1])
        choices.append((room + .77*progress, key))
    advance = max(choices)[1] if choices else direction(end, me)
    line = sorted((p[0] for p in opponents), reverse=True)
    offside = max(0, ball[0], line[1] if len(line) >= 2 else 1)
    targets = []
    for i, pos in enumerate(ours):
        if i == active or i == 0 or not state["ours_active"][i] or pos[0] > offside+.002:
            continue
        distance = hypot(pos[0]-me[0], pos[1]-me[1])
        if not .055 < distance < .68 or pos[0] < me[0]-.10:
            continue
        clearance = lane_gap(me, pos, opponents)
        receiver_gap = min((hypot(pos[0]-x,pos[1]-y) for x,y in opponents), default=2)
        if clearance < .026 or receiver_gap < .06:
            continue
        progress = pos[0]-me[0]
        targets.append((progress + .6*min(.16,clearance) + .4*min(.2,receiver_gap) - .15*distance,
                        direction(pos, me), distance, progress))
    outlet = "no open receiver"
    if targets:
        _, bearing, length, progress = max(targets)
        outlet = (f"{'forward' if progress > .05 else 'support'} receiver bearing {bearing}, "
                  f"{'aligned now' if bearing == held else 'turn to aim'}, {'short' if length < .28 else 'long'} pass")
    return (f"@ carries. Shot: {shot}. Pressure {'close' if pressure < .07 else 'light'}. "
            f"Open run bearing {advance}. Pass: {outlet}.")
