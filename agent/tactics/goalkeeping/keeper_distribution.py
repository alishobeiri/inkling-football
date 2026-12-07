"""Show the goalkeeper the open side when an attacker can block a central kick."""
from math import hypot, sqrt

from passing_targets import held_key
from tactical_context import xy


def report(state):
    if state["mode"] != "normal" or state["active"] != 0 or state["possession"] != [0, 0]:
        return None
    x, y = xy(state["ball"])
    if x > -.70:
        return None
    rivals = [xy(p) for p, on in zip(state["theirs"], state["theirs_active"]) if on]
    if not any(-.015 < px-x < .22 and abs(py-y) < .11 for px, py in rivals):
        return None
    friends = [xy(p) for p, on in zip(state["ours"][1:], state["ours_active"][1:]) if on and p[0] > x+.12]
    # Check the first 12 metres of each diagonal and the separation of its nearest outlet.
    def space(sign):
        dx, dy = 1/sqrt(2), sign/sqrt(2)
        def distance_to_launch(px, py):
            along = max(0, min(.22, (px-x)*dx + (py-y)*dy))
            return hypot(px-x-along*dx, py-y-along*dy)
        clearance = min(distance_to_launch(px, py) for px, py in rivals)
        outlets = [(px, py) for px, py in friends if sign*(py-y) > .05]
        openness = max((min(hypot(px-ox,py-oy) for ox,oy in rivals) for px,py in outlets),default=0)
        return clearance + .25*min(openness,.20)
    key = "9" if space(-1) >= space(1) else "3"
    side = "upper" if key == "9" else "lower"
    prefix = f"@ is the goalkeeper. An attacker is in the central kicking lane. The {side} diagonal has more room. "
    if held_key(state) != key:
        return prefix + f"{key}=face upfield toward that touchline | h=kick along the current heading"
    return prefix + f"h=loft the ball up that side now | {key}=carry farther along that side"
