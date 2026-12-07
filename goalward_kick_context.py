"""Show the actual run of an outfielder considering a kick near their own goal."""
from math import dist

from outlet_pass_intent import pair
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from sampling_protocol import BALANCED_SUFFIX, MENU_SUFFIX
from short_pass_projection import projected, UNIT
from shot_preparation import metres


SYSTEM = ("You control @. We defend the goal on the left. Body momentum can persist after turning "
          "the aim. Choose the action that keeps the ball out of our goal and escapes the pressure."
          + MENU_SUFFIX)
LOFT_SYSTEM = ("You control @. Our goal is left. On a recovery, the stick can already point upfield "
               "while your feet and the ball are still moving back. A loft from that body position can "
               "bounce past our keeper. If there is room, turn out first and choose a pass on the next touch. "
               "Choose the safer exit." + MENU_SUFFIX)


def offer(s, original, describe_loft=False):
    n = s["active"]
    if original not in ("s", "h") or not n or s["mode"] != "normal" or s["possession"] != [0, n]:
        return
    ball = metres(s["ball"])
    depth, width = ball[0] + 54.4, ball[1]
    velocity = metres(s["ours_direction"][n])
    if not (0 < depth <= 22 and abs(width) <= 12 and s["ball"][2] < 1 and velocity[0] <= -.22):
        return
    # Both escape headings have an upfield component. Choose the nearer touchline.
    escape = "9" if width < 0 else "3"
    here = metres(s["ours"][n])
    exit_point = tuple(p + 3 * u for p, u in zip(here, UNIT[escape]))
    other = [projected(s, "theirs", j, 3) for j, on in enumerate(s["theirs_active"]) if on]
    gap = min(dist(v, exit_point) for v in other)
    heading = KEY_TO_ACTION.get(held_key(s), "none").replace("_", " ")
    kick = "shoot" if original == "s" else "loft the ball"
    text = (f"@ #{n} has the ball {depth:.0f} m from our own goal line, {abs(width):.0f} m from centre. "
            f"Aim {heading}. Body still travelling toward our goal at {-10 * velocity[0]:.0f} m/s. "
            f"A rival is about {gap:.0f} m from the upfield exit point. ")
    options = [f"{original}={kick} on this touch",
               f"{escape}=turn diagonally upfield toward the near touchline"]
    if describe_loft and original == "h":
        ball_vx = metres(s["ball_direction"])[0]
        keeper_gap = dist(ball, metres(s["ours"][0]))
        travel = "toward" if ball_vx < 0 else "away from"
        text += (f"The ball is moving {travel} our goal at {abs(10 * ball_vx):.0f} m/s. "
                 f"Our keeper is {keeper_gap:.0f} m from the ball. ")
        options = ["h=loft now while travelling back, risking a ball across our goalmouth",
                   f"{escape}=carry upfield and wide to turn the body before passing"]
    return [text + " | ".join(order) for order in (options, options[::-1])]


def choose_kick(s, original, choose, rank_on_split=False, describe_loft=False):
    menus = offer(s, original, describe_loft)
    if not menus:
        return original, None
    system = LOFT_SYSTEM if describe_loft and original == "h" else SYSTEM
    votes = [choose(pair(system, text)) for text in menus]
    escape = "9" if s["ball"][1] < 0 else "3"
    assert all(v in (original, escape) for v in votes)
    if votes[0] == votes[1]:
        return votes[0], votes
    if rank_on_split:
        balanced = system.removesuffix(MENU_SUFFIX) + BALANCED_SUFFIX
        key = choose(pair(balanced, menus[0]))
        assert key in (original, escape)
        return key, votes
    return original, votes
