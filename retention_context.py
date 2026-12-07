"""Show reachable passing outlets and a shielding option while protecting possession."""
from math import hypot

from passing_targets import held_key, receiver_on_heading, receivers
from tactical_context import KEYS, direction, xy


def report(state, previous, config):
    if state["mode"] != "normal":
        return None
    side, owner = state["possession"]
    n = state["active"]
    held = held_key(state)
    protecting = "dribble" in state["sticky"]
    if side != 0 and protecting:
        return "We have lost the ball with close dribbling still held. D=release dribble and recover running speed | 5=hold current controls"
    if side != 0 or owner != n or n == 0:
        return None
    us, them = state["score"]
    if us <= them and config.get("ahead_only", True):
        return None
    mx,my,targets = receivers(state,previous)
    if not targets or mx < -.62 or mx > .71:
        return None
    opponents = [(xy(p),xy(v)) for p,v,on in zip(state["theirs"],state["theirs_direction"],state["theirs_active"]) if on]
    if not opponents:
        return None
    nearby = min(hypot(x-mx,y-my) for (x,y),_ in opponents)
    line = sorted((p[0] for p,_ in opponents),reverse=True)
    onside = max(state["ball"][0], 0, line[1] if len(line)>1 else 1)
    options = []
    for key in KEYS:
        receiver,x,y = receiver_on_heading(mx,my,targets,key,config["aim_distance"])
        if receiver == 0 or state["ours"][receiver][0] > onside+.002 or x < -.64:
            continue
        length = hypot(x-mx,y-my)
        if not .085 < length < .54:
            continue
        # Compare ball flight and opposition travel time at four points along
        # the route. This estimate uses only the current opposing movement.
        margin = 30
        for fraction in (.25,.5,.75,1.):
            flight = 2+fraction*length/.047
            px,py = mx+(x-mx)*fraction,my+(y-my)*fraction
            for (ox,oy),(vx,vy) in opponents:
                gap = hypot(ox+2*vx-px,oy+2*vy-py)
                margin = min(margin,gap/.013-flight)
        if margin < 1.3:
            continue
        progress = x-mx
        # Prefer a short pass we can execute before pressure reaches @.
        value = min(margin,12) - 5*length + 3*progress + (4 if key==held else 0)
        options.append((value,key,receiver,progress))
    if options:
        _,key,receiver,progress = max(options)
        way = "forward" if progress > .055 else "sideways" if progress > -.07 else "back"
        if key == held:
            return f"We have a safe {way} outlet already on our heading. p=pass now to that teammate | 5=keep carrying"
        if nearby > .064 or protecting:
            return f"A free teammate offers a safe {way} outlet. {key}=face the passing lane | 5=continue our current run"
    if nearby < .095 and not protecting:
        return "No immediate clean pass under pressure. d=shield the ball with close dribbling | 6=try to carry forward"
    if nearby > .15 and protecting:
        return "The nearest defender has dropped away. D=release close dribbling to advance at normal pace | 5=keep shielding"
    return None
