"""Offer the controlled defender an inside approach when a carrier can enter a higher-risk zone."""
from math import copysign, dist, floor

from passing_targets import held_key
from player_context import KEY_TO_ACTION
from tactical_context import direction, xy

LENGTH_SCALE = 54.4
NX, NY = 16, 9


def concede_rate(grid, x, y):
    """Interpolate the empirical medium opponent-possession rate at a raw GRF coordinate."""
    col = max(0., min(NX - 1., (x + 1.) * NX / 2. - .5))
    row = max(0., min(NY - 1., (y + .42) * NY / .84 - .5))
    j, i = floor(col), floor(row)
    dx, dy = col - j, row - i
    def across(r):
        return (1-dx)*grid[r*NX+j] + dx*grid[r*NX+min(j+1,NX-1)]
    return (1-dy)*across(i) + dy*across(min(i+1,NY-1))


def approach(state, grid):
    side, carrier = state["possession"]
    shirt = state["active"]
    if side != 1 or not shirt or not carrier or state["mode"] != "normal":
        return None
    bx, by = state["ball"][:2]
    if not (-.93 < bx < -.20 and .065 < abs(by) < .34):
        return None
    mx, my = xy(state["ours"][shirt])
    ball = xy(state["ball"])
    gap = dist((mx, my), ball)*LENGTH_SCALE
    if not 2.4 <= gap <= 11 or mx > bx+.025:
        return None
    # Compare the central cut with a run down the line at the same depth.
    depth = max(-.98, bx-.13)
    inner = copysign(max(0, abs(by)-.09), by)
    wide = copysign(min(.42, abs(by)+.025), by)
    inside_risk = concede_rate(grid, depth, inner)
    wide_risk = concede_rate(grid, depth, wide)
    if inside_risk < 7 or inside_risk-wide_risk < 3 or inside_risk < 1.5*wide_risk:
        return None
    vx, vy = xy(state["theirs_direction"][carrier])
    toward = ball[0]+3*vx, ball[1]+3*vy
    guard = toward[0]-.05, toward[1]-copysign(.055, by)
    for j, (p, on) in enumerate(zip(state["ours"], state["ours_active"])):
        if on and j not in (0, shirt) and dist(xy(p), guard)*LENGTH_SCALE < 2:
            return None
    ux, uy = xy(state["ours_direction"][shirt])
    head = mx+2*ux, my+2*uy
    cover = direction(guard, head)
    if dist((mx, my), guard)*LENGTH_SCALE < 1.25 or cover=="5":
        cover = "x" if held_key(state) else "5"
    chase = direction(toward, head)
    if chase == cover or chase == "5":
        return None
    return cover, chase


def messages(game, index):
    cfg = game["features"]["field_value_defense"]
    state = game["decisions"][index]["state"]
    route = approach(state, cfg["opponent_concede_pct"])
    if route is None:
        return None
    cover, chase = route
    def label(k):
        return KEY_TO_ACTION[k].replace("_", " ")
    choices = {cover: f"{label(cover)} to guard the inside route", chase: f"{label(chase)} to meet their ball carrier"}
    prompt = ("@ is goal-side. Their carrier can cut inside or run down the wing. In past medium games, "
              "their scoring chance from the inside zone was at least 50% higher than from the wide zone. "
              + " | ".join(f"{key}={choices[key]}" for key in sorted(choices)))
    return [dict(role="system", content=cfg["system"]), dict(role="user", content=prompt)]
