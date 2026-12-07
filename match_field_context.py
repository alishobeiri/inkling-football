"""Give the controller the score, clock, passing options and goal-side cover."""
from math import hypot

from demonstration_context import SCALE, TACTICS as BUTTONS, measurements
from live_field_context import bearing
from tactical_context import xy

TACTICS = BUTTONS + (" Bearings are keypad directions from @. Aim before kicking. "
                    "Use the score and time to decide how much risk to take. Cover counts outfield teammates "
                    "between the ball and our goal, within eight metres of the direct route.")


def distance(metres):
    for limit in (2, 5, 10, 20, 35):
        if metres < limit:
            return f"under {limit} m"
    return "35 m or more"


def zone(x, y):
    if abs(x) > SCALE - 16.5 and abs(y) <= 20.16:
        return "our penalty area" if x < 0 else "their penalty area"
    third = "defensive third" if x < -SCALE/3 else "attacking third" if x > SCALE/3 else "middle third"
    return third + (", on the wing" if abs(y) > 20.16 else ", central")


def describe(state, facts):
    f = facts
    bx, by = f["ball upfield from centre"], f["ball below centre"]
    n = state["active"]
    held = next((k for k in "63214789" if f["direction held "+k]), "none")
    clock = min(89, max(0, (3000-state["steps_left"])*90//3000))
    clock_band = f"{clock//15*15}–{clock//15*15+15} min"
    ours, theirs = state["score"]
    prefix = f"{ours}–{theirs} (us first), {clock_band}. Ball in {zone(bx,by)}. "
    controls = f"Direction held {held}. Sprint {'on' if f['sprint held'] else 'off'}."
    if state["mode"] != "normal":
        side = "Ours" if f["we own ball"] else "Theirs" if f["opponent owns ball"] else "Ball unclaimed"
        return prefix + f"{state['mode'].replace('_',' ')}. {side}. " + controls
    if f["@ owns ball"]:
        goal = bearing(SCALE-f["@ upfield from centre"], -f["@ below centre"])
        marker = bearing(f["defender ahead of @"], f["defender below @"])
        outlet = bearing(f["receiver ahead of @"], f["receiver below @"])
        lane = "open" if f["receiver lane clearance"] >= 3 else "marked"
        shot = "clear" if f["goalward lane clearance"] >= 3 else "blocked"
        receivers = sum(on and i != n and x*SCALE > SCALE-16.5 and abs(y*SCALE)<=20.16
                        for i,(p,on) in enumerate(zip(state["ours"],state["ours_active"])) for x,y in [xy(p)])
        who = "Keeper @" if n==0 else "@"
        return (prefix + f"{who} in possession. Goal {goal}, {distance(f['distance to their goal'])}, lane {shot}. "
                f"Marker {marker}, {distance(f['nearest defender distance'])}. Outlet {outlet}, {lane}. "
                f"Teammates in their box {receivers}. " + controls)
    side = "Their carrier" if f["opponent owns ball"] else "Our teammate has it" if f["we own ball"] else "Loose ball"
    me = "goal-side of ball" if f["ball ahead of @"] >= 0 else "upfield of ball"
    ball = bearing(f["ball ahead of @"], f["ball below @"])
    meet = bearing(f["ball ahead of @ in four ticks"], f["ball below @ in four ticks"])
    cover = 0
    for i,(p,on) in enumerate(zip(state["ours"],state["ours_active"])):
        x,y = (v*SCALE for v in xy(p))
        if on and i not in (0,n) and -SCALE < x < bx:
            cross = abs((bx+SCALE)*y - by*(x+SCALE))
            cover += cross / hypot(bx+SCALE, by) <= 8
    return (prefix + f"{side}. @ {me}. Ball {ball}, {distance(f['distance from @ to ball'])}. "
            f"Four-tick meeting bearing {meet}. Goal-side cover {cover}. " + controls)


def messages(game, index):
    rows = game["decisions"]
    state = rows[index]["state"]
    return [{"role":"system","content":game["system_prompt"]},
            {"role":"user","content":describe(state, measurements(state, rows[max(0,index-4):index]))}]
