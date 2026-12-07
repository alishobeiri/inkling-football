"""Offer a press according to which defender is covering the route to goal."""
from math import hypot

from tactical_context import direction, xy


def report(state, cfg):
    side, owner = state["possession"]
    n = state["active"]
    personal = "pressure" in state["sticky"]
    support = "team_pressure" in state["sticky"]
    if state["mode"] != "normal" or side == 0 or not n:
        if cfg.get("release_on_regain"):
            if personal:
                return "Personal pressure is still held after the phase changed. C=release our press | 5=keep it held"
            if support:
                return "Teammate pressure is still held after the phase changed. B=release teammate press | 5=keep it held"
        if personal:
            return "We have changed phase. C=release personal pressure for ball control | 5=keep the press held"
        if support:
            return "We have changed phase. B=release teammate pressure to restore shape | 5=keep the press held"
        return None
    if side != 1:
        return None
    ball = xy(state["ball"])
    me = xy(state["ours"][n])
    gap = hypot(ball[0]-me[0],ball[1]-me[1])
    others = [xy(p) for i,p in enumerate(state["ours"]) if i not in (0,n) and state["ours_active"][i]]
    if not others:
        return None
    vx,vy = xy(state["theirs_direction"][owner])
    future = (max(-.97,ball[0]+6*vx), ball[1]+6*vy)
    challenge = direction(future,me)
    guard = (max(-.97, future[0]-.13), future[1]*.66)
    cover = direction(guard,me)
    helpers = [p for p in others if p[0] < ball[0]-.045 and abs(p[1]-guard[1]) < .22]
    helper_distance = min(hypot(x-future[0],y-future[1]) for x,y in others)
    near_goal = ball[0] < cfg.get("guard_from", -.20)
    last_man = near_goal and (not helpers or min(x for x,y in helpers) > me[0]+.025)
    covered = len(helpers) >= 1
    if last_man or cfg.get("team_first") and near_goal and helper_distance < gap+.05:
        if personal:
            return f"@ is covering the last central route. C=release the personal chase to stay goal-side | {challenge}=continue the chase"
        if not support and helper_distance < .55:
            return f"@ guards the route to goal; a teammate can close their carrier. b=call covering teammate to press | {cover}=drop without asking for help"
        if support:
            return f"A teammate is closing the ball. {cover}=keep @ between the carrier and our goal | {challenge}=leave cover and challenge"
        return None
    if support and covered and gap < .085:
        return f"@ can now win this duel with cover behind. B=release the second defender back into shape | {challenge}=continue the double press"
    if covered and gap < cfg.get("press_gap",.26):
        if not personal:
            return f"We have goal-side cover and @ can close their carrier. c=engage the personal press | {cover}=drop away from the ball"
        return f"Our personal press is on with cover behind. {challenge}=track the carrier's next touch | C=release pressure and drop"
    return None
