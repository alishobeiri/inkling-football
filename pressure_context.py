"""Show whether a native press is available or already held in the current match state."""
from math import hypot
from tactical_context import direction, xy


def report(state, cfg):
    side, owner = state["possession"]
    active = state["active"]
    individual = "pressure" in state["sticky"]
    teammate = "team_pressure" in state["sticky"]
    if state["mode"] != "normal" or side == 0 or active == 0:
        if individual:
            return "Personal pressure is still held after the phase changed. C=release our press | 5=keep it held"
        if teammate:
            return "Teammate pressure is still held after the phase changed. B=release teammate press | 5=keep it held"
        return None
    ball = xy(state["ball"])
    me = xy(state["ours"][active])
    if side == -1 or ball[0] > cfg.get("line", .5):
        if individual and (side == -1 and state["ball_direction"][0] > .01 or ball[0] > .55):
            return "Their possession has broken up. C=release personal press to intercept independently | 5=keep pressing"
        if teammate and ball[0] > .35:
            return "Ball moving away from our goal. B=release teammate back to shape | 5=keep calling the press"
        return None
    gap = hypot(me[0]-ball[0],me[1]-ball[1])
    others = [xy(p) for i,p in enumerate(state["ours"]) if i not in (0,active) and state["ours_active"][i]]
    nearby = min((hypot(x-ball[0],y-ball[1]) for x,y in others),default=2)
    cover = direction((max(-.97,ball[0]-.105),ball[1]*.70),me)
    chase = direction(ball,me)
    use_team = cfg.get("teammate", True) and gap > cfg.get("help_gap",.105) and nearby < cfg.get("help_radius",.22)
    if individual and use_team and cfg.get("handoff"):
        return f"Another defender can reach their carrier. C=release our personal press to cover | {chase}=continue closing personally"
    if teammate and not use_team and gap < .07:
        return f"@ is now close enough to challenge without help. B=release teammate to cover | {chase}=double up on carrier"
    if use_team:
        if not teammate:
            return f"Their carrier is out of @'s immediate reach; a teammate can close. b=call teammate to press | {cover}=cover without calling help"
        return f"A teammate is pressing their carrier. {cover}=screen the pass toward our goal | {chase}=join the challenge"
    if not individual and gap < cfg.get("press_gap",.19):
        return f"Their carrier is in pressing range and our pressure button is off. c=engage personal pressure | {chase}=track manually"
    if individual:
        if cfg.get("sustain") and gap < cfg.get("release_gap", .38):
            return ("Their player still has the ball. @ is actively pressing and can continue the challenge. "
                    "5=keep pressure engaged on the carrier | C=abandon the challenge now")
        return f"Personal pressure is active on their carrier. {chase}=steer the press toward the ball | C=release pressure to drop off"
    return None
