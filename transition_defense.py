"""Describe a breakaway using the carrier's momentum and the cover still between them and goal."""
from math import hypot

from passing_targets import held_key
from tactical_context import direction, xy


def report(state, config):
    if state["mode"] != "normal" or state["active"] == 0:
        return None
    side, carrier = state["possession"]
    if side != 1:
        return None
    ball = xy(state["ball"])
    vx, vy = xy(state["theirs_direction"][carrier])
    if ball[0] > config.get("start_x", -.16) or vx > -.002:
        return None
    player = state["active"]
    me = xy(state["ours"][player])
    gap = hypot(me[0]-ball[0], me[1]-ball[1])
    if me[0] < ball[0]+config.get("beaten_margin", .024) or gap > .40:
        return None
    if config.get("flank_only") and abs(ball[1]) < .18:
        return None
    held = held_key(state)
    speed = "sprint" in state["sticky"]
    pressing = "pressure" in state["sticky"]
    support = "team_pressure" in state["sticky"]
    teammates = [xy(p) for i,(p,on) in enumerate(zip(state["ours"],state["ours_active"]))
                 if on and i not in (player,0)]
    deeper = [p for p in teammates if p[0]<ball[0]-.045 and abs(p[1])<.40]
    near = min((hypot(x-ball[0],y-ball[1]) for x,y in teammates),default=2)
    lead = min(14, max(4, gap/.012))
    toward = direction((max(-.965,ball[0]+vx*lead-.043),
                        (ball[1]+vy*lead)*.80),me)
    chase = direction(ball,me)
    if config.get("help") and not support and near<.24 and len(deeper)>=2:
        return (f"Their runner has beaten @. A second defender can press with cover behind. "
                f"b=send that teammate to the ball | {toward}=recover toward our goal")
    if pressing:
        return (f"@ is chasing from behind with personal pressure held. "
                f"C=release the ball chase to recover inside | {chase}=continue chasing the carrier")
    if held==toward and not speed and state["active_tired"]<.80:
        return (f"Their runner is through. @ is facing the recovery route and sprint is off. "
                f"r=sprint back inside the carrier | {toward}=keep jogging")
    if toward==chase:
        return (f"Their runner is ahead of @ on a breakaway. {toward}=recover on the inside route | "
                "c=press the runner from behind")
    return (f"Their runner is ahead of @ on a breakaway. {toward}=cut off the route toward goal | "
            f"{chase}=follow their current position")
