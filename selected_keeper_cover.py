"""Show the controlled goalkeeper when an outfielder can play the approaching ball."""
from math import dist

from passing_targets import held_key
from phase_controls import keys_for
from sampling_protocol import DELIBERATION, MENU_SUFFIX
from short_pass_projection import projected
from shot_preparation import metres
from tactical_context import direction

SYSTEM = ("You control @, our goalkeeper. Our goal is on the left. When an outfielder can reach "
          "the next touch, keep your position to cover the goal. Come out if the attacker will "
          "beat the defender and you can win the ball. " + DELIBERATION + MENU_SUFFIX)
LABELS = keys_for(False, True)
FORWARD = {"3", "6", "9"}


def choice(rows, i, key):
    s = rows[i]["state"]
    side, carrier = s["possession"]
    if s["active"] != 0 or s["mode"] != "normal" or side == 0 or s["ball"][2] > 1.4:
        return
    held = held_key(s)
    if key not in FORWARD and (held not in FORWARD or key not in {"5", "r"}):
        return
    ball = metres(s["ball"])
    keeper = metres(s["ours"][0])
    if ball[0] > -22 or dist(keeper, ball) < 4:
        return
    # A teammate who just played a backpass cannot immediately intercept that same pass.
    passer = None
    if side == -1:
        for r in reversed(rows[max(0, i-20):i]):
            z = r["state"]
            if z["mode"] != "normal" or z["score"] != s["score"]:
                break
            last_side, shirt = z["possession"]
            if last_side != -1:
                passer = shirt if last_side == 0 else None
                break
    velocity = metres(s["ball_direction"] if side == -1 else s["theirs_direction"][carrier])
    for t in (2, 4, 6):
        touch = (ball[0] + t * velocity[0], ball[1] + t * velocity[1])
        if abs(touch[0]) >= 54.4 or abs(touch[1]) >= 35:
            continue
        outfield = [(dist(projected(s, "ours", shirt, t), touch), shirt) for shirt, on in
                    enumerate(s["ours_active"]) if on and shirt and shirt != passer]
        if not outfield:
            return
        gap, shirt = min(outfield)
        keeper_gap = dist(projected(s, "ours", 0, t), touch)
        rival_gap = min(dist(projected(s, "theirs", j, t), touch)
                        for j, on in enumerate(s["theirs_active"]) if on)
        if gap > 2.5 or gap + 2 > keeper_gap or (side == -1 and gap > rival_gap + .6):
            continue
        depth = keeper[0] + 54.4
        if depth <= 2:
            move = "x" if held else "5"
            action = "release movement and hold your line" if held else "hold your line"
        else:
            near_post_y = max(-2.8, min(2.8, touch[1] * .18))
            move = direction((-53.2, near_post_y), keeper)
            action = f"{LABELS[move].replace('_', ' ')} to cover the goal"
        if move == key:
            return
        options = [f"{move}={action}", f"{key}={LABELS[key].replace('_', ' ')}"]
        if (s["steps_left"] + shirt) % 2:
            options.reverse()
        facts = (f"@ is the keeper, {depth:.1f} m off the line. At the projected touch in {t/10:.1f} s, "
                 f"our #{shirt} is {gap:.1f} m away, you {keeper_gap:.1f} m, nearest opponent "
                 f"{rival_gap:.1f} m. ")
        return facts + " | ".join(options), dict(selected_keeper="start", original=key, move=move, shirt=shirt)
