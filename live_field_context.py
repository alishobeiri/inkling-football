"""Give Inkling a short, phase-specific description of the current pitch."""
from math import atan2, floor, hypot, pi

from demonstration_context import SCALE, TACTICS as BUTTONS, measurements

TACTICS=BUTTONS+" Bearings use the same keypad as movement. A pass follows the held direction. A meeting bearing projects the ball and your movement four ticks ahead."


def bearing(dx,dy):
    if hypot(dx,dy)<.20:
        return "here"
    return "63214789"[floor(atan2(dy,dx)/(pi/4)+.5)%8]


def describe(f):
    held=next((k for k in "63214789" if f["direction held "+k]),"none")
    x=f["ball upfield from centre"]
    zone="our box" if x< -36 else "our half" if x<0 else "their half" if x<36 else "their box"
    side="our ball" if f["we own ball"] else "their ball" if f["opponent owns ball"] else "loose ball"
    recent=next((k for k in ("shot","loft","short pass","long pass") if f["last button "+k]),None)
    sprint="on" if f["sprint held"] else "off"
    ball=bearing(f["ball ahead of @"],f["ball below @"])
    if not f["open play"]:
        mode=next((n for n in ("corner","free kick","goal kick","throw in","penalty","kickoff") if f[n]),"restart")
        return f"{mode.capitalize()}, {side}. Ball {ball} from @. Facing {held}."
    if f["@ owns ball"]:
        if f["@ is goalkeeper"]:
            role="Keeper on the ball"
        else:
            role="@ on the ball"
        blocker=bearing(f["defender ahead of @"],f["defender below @"])
        pressure=f"marker within 4 m at {blocker}" if f["nearest defender distance"]<=4 else "space"
        goal=bearing(SCALE-f["@ upfield from centre"],-f["@ below centre"])
        target=bearing(f["receiver ahead of @"],f["receiver below @"])
        lane="clear" if f["receiver lane clearance"]>=3 else "marked"
        text=f"{role}, {zone}, {pressure}. Goal {goal}. Outlet {target} {lane}. Facing {held}, sprint {sprint}."
    else:
        gap=f["distance from @ to ball"]
        reach="within 1 m" if gap<1 else "within 4 m" if gap<4 else "within 10 m" if gap<10 else "over 10 m"
        meet=bearing(f["ball ahead of @ in four ticks"],f["ball below @ in four ticks"])
        cover="goal-side" if f["ball ahead of @"]>=0 else "chasing back"
        role="keeper" if f["@ is goalkeeper"] else "@"
        text=f"{side.capitalize()}, {zone}. {role} {cover}, ball {reach}, meeting bearing {meet}. Facing {held}, sprint {sprint}."
    return text+(f" Last press {recent}." if recent else "")


def messages(game,index):
    rows=game["decisions"]
    facts=measurements(rows[index]["state"],rows[max(0,index-4):index])
    return [{"role":"system","content":game["system_prompt"]},{"role":"user","content":describe(facts)}]
