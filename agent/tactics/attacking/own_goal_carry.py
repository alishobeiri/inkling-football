"""Offer an early turn out of the goalmouth while our outfielder still has the ball."""
from math import dist

from sampling_protocol import MENU_SUFFIX
from tactical_context import xy
from turnover_steps import VECTORS


SYSTEM = ("You control @. Our goal is on the left. When your momentum is taking the ball back "
          "across the face of our goal, take your next touch toward the nearer touchline if there "
          "is room. Choose one displayed button." + MENU_SUFFIX)
METRES = 54.4


def opportunity(s, key):
    n = s["active"]
    if (key not in ("1", "4", "7") or not n or s["mode"] != "normal"
            or s["possession"] != [0, n] or s["ball"][2] > .9):
        return None
    bx, by = xy(s["ball"])
    depth, width = (1 + bx) * METRES, by * METRES
    if not 3 < depth < 22 or not 1 <= abs(width) < 12:
        return None
    vx, vy = xy(s["ours_direction"][n])
    ball_vx, _ = xy(s["ball_direction"])
    if vx * METRES > -.2 or ball_vx * METRES > -.15:
        return None
    out = 1 if by > 0 else -1
    if VECTORS[key][1] * out > 0 or (abs(width) > 4 and vy * out * METRES > -.10):
        return None
    rivals = [xy(p) for p,on in zip(s["theirs"], s["theirs_active"]) if on]
    if not rivals:
        return None
    # Test the space we would turn into while allowing for the carrier's existing momentum.
    end = bx + 2 * vx, by + 2 * vy + out * .075
    if min(dist(end, r) for r in rivals) * METRES < 2.5:
        return None
    return dict(wide="2" if out==1 else "8", depth=round(depth), width=round(abs(width)))


def first_text(f, key):
    return (f"Our outfielder has the ball {f['depth']} m from our goal line and {f['width']} m "
            f"from the middle. Your run is carrying the ball toward our goal. "
            f"{f['wide']}=turn out toward the near touchline | {key}=continue running back")
