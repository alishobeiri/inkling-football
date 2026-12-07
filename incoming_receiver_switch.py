"""Offer a defensive switch using the current flight and an estimated opponent receiver."""
from math import dist, hypot

from crowded_regain import MOVEMENT
from defensive_switch import SWITCH_RULES
from sampling_protocol import MENU_SUFFIX
from shot_preparation import metres
from wide_delivery import forecast


SYSTEM = ("You defend the left goal as @. Anticipate a shot by the receiver. When another defender "
          "has a shorter route, consider switching before the ball arrives. Check the new shirt at "
          "the next decision. " + SWITCH_RULES + MENU_SUFFIX)
SHAPE = ("You control @. Defend the left goal. Judge whether the pass really needs a change of marker. "
         "A nearby teammate may already protect the receiver. Switching can take you away from cover "
         "or give you someone other than that teammate. Keep a defender between the receiver and goal. "
         + SWITCH_RULES + MENU_SUFFIX)


def incoming(prev, s, cfg):
    if (prev["mode"] != "normal" or s["mode"] != "normal" or prev["score"] != s["score"] or
            prev["possession"][0] != 1 or s["possession"][0] != -1 or s["active"] == 0):
        return
    if s["ball"][0] > .25 or hypot(*metres(s["ball_direction"])) < .65:
        return
    kicker = prev["possession"][1]
    pred = forecast(s, {"kicker": kicker}, cfg)
    if not (11 < pred["index"] < 22 and pred["index"] != 11+kicker and pred["probability"] >= .55):
        return
    x, y = pred["target"]
    if 3 <= pred["eta"] <= 30 and -55 < x <= -18 and abs(y) < 32:
        return pred


def offer(s, key, pred):
    if pred is None or key not in MOVEMENT:
        return
    actor = s["active"]
    runner = pred["index"] - 11
    runner_pos = metres(s["theirs"][runner])
    gaps = {j: dist(metres(p), runner_pos) for j, (p, on) in enumerate(zip(s["ours"], s["ours_active"])) if j and on}
    nearest = min(gaps, key=gaps.get)
    if nearest == actor or gaps[nearest] + 2.5 > gaps[actor] or gaps[nearest] > 14:
        return
    text = (f"The ball is travelling toward their #{runner}. Estimated chance of receiving "
            f"{pred['probability']:.0%}, arrival in {pred['eta']/10:.1f} s, "
            f"{54.4 + pred['target'][0]:.0f} m from our goal line. You control @ #{actor}, "
            f"{gaps[actor]:.1f} m from this runner. Our #{nearest} is {gaps[nearest]:.1f} m away. ")
    choices = [f"{key}={MOVEMENT[key]} with @ #{actor}", "w=request a switch while the pass travels"]
    return text + " | ".join(choices), text + " | ".join(reversed(choices))
