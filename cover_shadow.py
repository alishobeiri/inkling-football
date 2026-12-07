"""Close a passer from the side of his passing lane to a nearby runner."""
from math import dist

from tactical_context import direction, xy


def approach(s, runner):
    """Return the movement button, or personal pressure when the defender occupies the lane."""
    me = xy(s["ours"][s["active"]])
    side, shirt = s["possession"]
    if side != 1 or shirt in (0, runner) or not s["theirs_active"][runner]:
        return None
    passer = xy(s["theirs"][shirt])
    run = xy(s["theirs"][runner])
    pv = xy(s["theirs_direction"][shirt])
    rv = xy(s["theirs_direction"][runner])
    # Lead the players by 0.2 and 0.3 seconds. All points use pitch length for both axes.
    b = passer[0]+2*pv[0], passer[1]+2*pv[1]
    q = run[0]+3*rv[0], run[1]+3*rv[1]
    length = dist(b,q)
    if length*54.4 < 2:
        return None
    ux,uy = (q[0]-b[0])/length,(q[1]-b[1])/length
    dx,dy = me[0]-b[0],me[1]-b[1]
    along,across = (dx*ux+dy*uy)*54.4, abs(dx*uy-dy*ux)*54.4
    if -.25<=along<=3.4 and across<=1.15:
        return "c"
    step = 1.65/54.4
    return direction((b[0]+step*ux,b[1]+step*uy),me)
