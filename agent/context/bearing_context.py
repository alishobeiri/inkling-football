"""Describe the pitch using directions toward the ball, shooting lane and passing options."""
from math import hypot

from demonstration_context import SCALE, leaf, measurements


def bearings(f):
    pairs = [
        ("approach to the ball", f["ball ahead of @"], f["ball below @"]),
        ("interception in four ticks", f["ball ahead of @ in four ticks"], f["ball below @ in four ticks"]),
        ("nearest marker", f["defender ahead of @"], f["defender below @"]),
        ("forward outlet", f["receiver ahead of @"], f["receiver below @"]),
        ("their goal", SCALE-f["@ upfield from centre"], -f["@ below centre"]),
        ("recovery toward our goal", -SCALE-f["@ upfield from centre"], -f["@ below centre"]),
        ("ball travel", f["ball forward speed"], f["ball downward speed"]),
        ("our current run", f["@ forward speed"], f["@ downward speed"]),
    ]
    for name, dx, dy in pairs:
        length = max(.03,hypot(dx,dy))
        f[name+" forward component"] = round(dx/length,3)
        f[name+" downward component"] = round(dy/length,3)
    return f


def messages(game,index):
    rows=game["decisions"]
    tree=game["features"]["football_bearings"]
    f=bearings(measurements(rows[index]["state"],rows[max(0,index-4):index]))
    return [{"role":"system","content":game["system_prompt"]},
            {"role":"user","content":tree["descriptions"][str(leaf(f,tree))]}]
