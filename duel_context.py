"""Describe a defender's closing speed and the options that are reachable this turn."""
from math import hypot

from game_management import report as match_report
from tactical_context import direction, xy


def report(state, previous, config):
    ordinary = match_report(state, config)
    duel = config["duel"]
    active = state["active"]
    side, owner = state["possession"]
    if state["mode"] != "normal":
        return ordinary
    if active == 0 and side == 0 and owner == 0 and state["ours"][0][0] < -.65:
        if "right" in state["sticky"]:
            return "Our keeper holds the ball facing upfield. l=distribute upfield | p=play a short pass"
        return "Our keeper holds the ball near our goal without an upfield aim. 6=face upfield before distribution | p=pass with current aim"
    if side != 1 or active == 0 or state["ball"][0] > duel.get("line", .10):
        return ordinary
    me = xy(state["ours"][active])
    ball = xy(state["ball"])
    gap = hypot(ball[0] - me[0], ball[1] - me[1])
    vx, vy = xy(state["theirs_direction"][owner])
    if previous and previous["active"] == active and previous["possession"] == state["possession"]:
        old_me = xy(previous["ours"][active])
        old_ball = xy(previous["ball"])
        old_gap = hypot(old_ball[0] - old_me[0], old_ball[1] - old_me[1])
        losing_ground = gap > old_gap + .003
    else:
        losing_ground = False
    # Two simulation ticks elapse before the next choice. A defender coming from
    # behind needs to meet the runner's next touch as the runner passes.
    look = min(15, max(2, gap / .010))
    target = (max(-.98, ball[0] + look * vx), ball[1] + look * vy)
    cut = direction(target, me)
    if duel.get("slide") and gap < .046 and me[0] <= ball[0] + .005 and ball[0] > -.74:
        return f"Goal-side defender, ball within sliding reach before the carrier's next touch. t=tackle the exposed ball now | {cut}=stay on feet and track runner"
    if vx >= -.002 or gap < .042:
        return ordinary
    if losing_ground and "sprint" not in state["sticky"] and gap < .35:
        return f"Their carrier is moving toward our goal and pulling away from @. Sprint is off. r=start sprint to match their pace | {cut}=adjust heading at jogging pace"
    if me[0] > ball[0] - .04 and gap < .35:
        return f"Their carrier is running toward our goal. @ is tracking back. {cut}=cut across their next touch | 5=continue the current run"
    return ordinary
