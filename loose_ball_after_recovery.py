"""Read an unclaimed ball from our own half while both teams can still move."""
from math import dist, hypot

from crowded_regain import probability
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from running_ball import ball_at
from sampling_protocol import MENU_SUFFIX
from second_runner_cover import select
from short_pass_projection import UNIT
from tactical_context import direction, xy

SYSTEM = ("You control @ in an 11v11 match and defend the left goal. Our last touch has left the ball "
          "loose. Read the race for the next touch. If our teammate is already dealing with the ball, "
          "cover the route toward goal or track the free runner. If @ can reach it, contest it. "
          "Choose one displayed button." + MENU_SUFFIX)
M = 54.4
AGE = 8


def release(rows, i):
    if i < AGE:
        return
    s = rows[i]["state"]
    if s["mode"] != "normal" or s["possession"][0] != -1 or not s["active"]:
        return
    before = rows[i-AGE]["state"]
    if before["possession"][0] != 0 or before["ball"][0] >= 0 or before["mode"] != "normal":
        return
    if before["score"] != s["score"]:
        return
    if all(row["state"]["possession"][0] == -1 and row["state"]["mode"] == "normal"
           for row in rows[i-AGE+1:i]):
        return before["possession"][1]


def race(s):
    flight = xy(s["ball_direction"])
    if hypot(*flight)*M < .25:
        return
    times = (2, 4, 6, 8, 10, 12, 15, 18)
    points = [ball_at(s, t) for t in times]
    def arrivals(team):
        runners = []
        for n, (p, v, on) in enumerate(zip(s[team], s[team+"_direction"], s[team+"_active"])):
            if not on:
                continue
            x, y = xy(p)
            u, w = xy(v)
            choices = []
            for t, ball in zip(times, points):
                inertia = min(3, t)
                gap = M * dist((x + inertia*u, y + inertia*w), ball)
                remaining = max(0, gap - .64*max(0, t-inertia) - 1)
                choices.append((t + remaining/.64, t, gap))
            arrival, steps, gap = min(choices)
            runners.append((arrival, n, steps, gap))
        return sorted(runners)
    ours, theirs = arrivals("ours"), arrivals("theirs")
    a, b = ours[0], theirs[0]
    vec = [a[0]-b[0], a[0], b[0], ours[1][0]-b[0], theirs[1][0]-a[0], a[3]-b[3],
           hypot(*flight)*M, s["ball"][2], s["ball_direction"][2], s["ball"][0],
           abs(xy(s["ball"])[1]), float(a[1] == s["active"]),float(a[1] == 0),float(b[1] == 0)]
    return vec, a, b, ball_at(s,b[2])


def offer(rows, i, key, model):
    if key not in UNIT and key not in ("5", "r", "R"):
        return
    if release(rows, i) is None:
        return
    s = rows[i]["state"]
    result = race(s)
    if result is None:
        return
    features, ours, theirs, spot = result
    confidence = probability(features, model["head"])
    if confidence < model["cut"] or not theirs[1] or not -.99 < spot[0] < 0 or abs(spot[1]) > .61:
        return
    n = s["active"]
    me = xy(s["ours"][n])
    vel = xy(s["ours_direction"][n])
    if M*dist(me,spot) > 26:
        return
    target = spot
    action = "contest the loose ball"
    if ours[1] != n or ours[0] > theirs[0]+3:
        runner = select(s,dict(receiver=theirs[1],shirt=ours[1],dest=spot,eta=theirs[2]),-1)
        if runner:
            pos, run = xy(s["theirs"][runner]), xy(s["theirs_direction"][runner])
            target = (pos[0]+3*run[0],pos[1]+3*run[1])
            action = f"cover the run of their #{runner}"
        else:
            action = "cover the route inside the likely receiver"
        length = max(.02, dist((-1.,0.),target))
        target = (target[0]-.065*(1+target[0])/length,target[1]-.065*target[1]/length)
    move = direction(target,(me[0]+2*vel[0],me[1]+2*vel[1]))
    if move not in UNIT or move == (key if key in UNIT else held_key(s)):
        return
    labels = [f"{key}={KEY_TO_ACTION[key].replace('_',' ')}",
              f"{move}={KEY_TO_ACTION[move].replace('_',' ')}, {action}"]
    if (i+n)%2:
        labels.reverse()
    text = (f"Our touch was 0.8 s ago. The ball is still loose. Estimated chance their team gets "
            f"the next control within 2.5 s: {confidence:.0%}. Likely challengers are our #{ours[1]} and their "
            f"#{theirs[1]}. @ #{n} is {dist(me,spot)*M:.1f} m from the projected ball. " + " | ".join(labels))
    return text,dict(original=key,alternative=move,options=[key,move],receiver=theirs[1],job=action)
