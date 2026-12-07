"""Describe the choice between maintaining a jog and sprinting on a defensive recovery line."""
from math import hypot
from player_context import ACTION_KEYS,ACTIONS
from tactical_context import direction,xy
from set_piece_context import report as base_report
from defensive_context import report as defense_report


def report(state, previous, config):
    params=config["pace"]
    text=defense_report(state,previous,config) if "defending" in config else base_report(state,config)
    if state["mode"]!="normal" or state["active"]==0:return text
    me=xy(state["ours"][state["active"]]); ball=xy(state["ball"])
    team,owner=state["possession"]
    sprint="sprint" in state["sticky"]
    held=next((k for k,a in zip(ACTION_KEYS[1:9],ACTIONS[1:9]) if a in state["sticky"]),None)
    if team==0 and owner==state["active"] and sprint:
        near=min((hypot(x-me[0],y-me[1]) for i,p in enumerate(state["theirs"])
                  if state["theirs_active"][i] for x,y in [xy(p)]),default=2)
        if me[0]<.55 and (near<params.get("release_gap",.12) or state["active_tired"]>.64):
            return "We have recovered possession with sprint still held. R=settle the ball by releasing sprint | 5=keep sprinting on current heading"
        return text
    if team==0 or sprint or state["active_tired"]>.78 and ball[0]>-.6:return text
    gap=hypot(ball[0]-me[0],ball[1]-me[1])
    if team==1:
        vx,vy=xy(state["theirs_direction"][owner]);lead=min(10,gap/.015)
        chase=direction((ball[0]+vx*lead,ball[1]+vy*lead),me)
        dangerous=ball[0]<params.get("press_line",.15) and (me[0]>ball[0]-.035 or vx<-.005)
    else:
        chase=direction(ball,me)
        dangerous=params.get("loose",False) and ball[0]<.25 and state["ball_direction"][0]<-.005
    if dangerous and gap>params.get("gap",.09):
        if held==chase:
            return f"Defensive recovery race. Already aligned with the intercept, sprint off. r=sprint to close the gap | {chase}=continue jogging on that line"
        if gap>.22:
            return f"Defensive recovery race. Need to turn first. {chase}=turn toward the intercept | 5=keep current heading"
    return text
