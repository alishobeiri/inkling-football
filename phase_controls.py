"""Native keeper rush and off-ball runs, exposed only in the relevant phase of play."""
from functools import lru_cache
from math import hypot

import defensive_switch
from passing_targets import held_key, receivers, receiver_on_heading
from pressure_controls import PRESSURE_RULES
from tactical_context import direction, xy

KEEPER_RULES = ("g calls our goalkeeper off the line to close a breakaway. G releases the call. "
                "The goalkeeper moves independently of @ and the call stays held until released.")
RUN_RULES = ("When @ has the ball, w asks a teammate chosen by the game to make a forward run. "
             "You still need to aim and pass. The runner must be onside when the ball is played.")


def options(features):
    return (bool(features.get("passing_target_comparison",{}).get("box_handoff")) or "assigned_duel" in features or "mark_or_press" in features or "defensive_intent" in features or "pressure" in features or "switch_followup" in features or "box_approach" in features or "shoulder_challenge" in features or "shooting_lane" in features,
            "defensive_switch" in features or "attacking_run" in features,
            "keeper_rush" in features or "box_approach" in features)


def keys_for(pressure, switch=False, keeper=False):
    keys=defensive_switch.keys_for(pressure,switch)
    return {**keys,"g":"keeper_rush","G":"release_keeper_rush"} if keeper else keys


def prompt_keys(system):
    return keys_for(PRESSURE_RULES in system,defensive_switch.SWITCH_RULES in system or RUN_RULES in system,
                    KEEPER_RULES in system)


@lru_cache(maxsize=8)
def native_controls(pressure, switch=False, keeper=False):
    name,indices,sticky=defensive_switch.native_controls(pressure,switch)
    if not keeper:
        return name,indices,sticky
    from gfootball.env import football_action_set as native
    actions=[*native.get_action_set({"action_set":name}),native.action_keeper_rush,native.action_release_keeper_rush]
    name+="_keeper"
    native.action_set_dict[name]=actions
    indices={str(a):i for i,a in enumerate(actions)}
    sticky=[str(a) for a in native.get_sticky_actions({"action_set":name})]
    assert set(keys_for(pressure,switch,keeper).values())==set(indices)
    return name,indices,sticky


def keeper_report(s, cfg):
    side,owner=s["possession"]
    ball=xy(s["ball"])
    keeper=xy(s["ours"][0])
    vx,vy=xy(s["ball_direction"])
    is_held="keeper_rush" in s["sticky"]
    if side==1:
        vx,vy=xy(s["theirs_direction"][owner])
    overhit=side==-1 and vx<-.006 and ball[0]<-.58 and s["ball"][2]<2.5
    near_goal=ball[0]<cfg.get("start_x",-.54) and abs(ball[1])<cfg.get("width",.31)
    distance=hypot(keeper[0]-ball[0],keeper[1]-ball[1])
    blockers=[xy(p) for i,(p,on) in enumerate(zip(s["ours"],s["ours_active"]))
              if on and i!=0 and keeper[0]+.015<p[0]<ball[0]-.02]
    length=max(distance,.001)
    screened=any(abs((x-keeper[0])*(ball[1]-keeper[1])-(y-keeper[1])*(ball[0]-keeper[0]))/length<.055
                 for x,y in blockers)
    threat=(s["mode"]=="normal" and s["active"]!=0 and near_goal and
            ((side==1 and vx<-.001 and not screened) or overhit and not screened) and distance<.48)
    if not threat:
        if is_held:
            return "The breakaway is over or a defender covers the route. G=release keeper rush to recover the goal | 5=keep calling the goalkeeper"
        return None
    aim=direction(ball,xy(s["ours"][s["active"]]))
    if is_held:
        return f"Our keeper is closing an unscreened breakaway. {aim}=track back with @ as the keeper closes | G=call off the rush"
    kind="a loose through ball" if overhit else "an attacker running through"
    return f"Our keeper faces {kind} with no defender screening the ball. g=rush the goalkeeper to narrow the angle | {aim}=recover with @ and leave the keeper on the line"


def run_report(game, index, cfg, base):
    s=game["decisions"][index]["state"]
    n=s["active"]
    if s["mode"]!="normal" or not n or s["possession"]!=[0,n]:
        return None
    me=xy(s["ours"][n])
    theirs=[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    if len(theirs)<2 or me[0]<-.32 or me[0]>.82:
        return None
    original=base[-1]["content"]
    if any(x in original for x in ("shoot at goal","shoot now","lob the cross now","clear immediately")):
        return None
    near=min(hypot(x-me[0],y-me[1]) for x,y in theirs)
    if near<.07 or "pressure" in s["sticky"]:
        return None
    line=max(0,s["ball"][0],sorted(x for x,y in theirs)[-2])
    prev=game["decisions"][index-1]["state"] if index else None
    mx,my,targets=receivers(s,prev)
    runners=[i for i,x,y in targets if i!=0 and s["ours"][i][0]<=line+.001
             and mx+.065<x<mx+.52 and abs(y)<.39]
    if not runners:
        return None
    recent=False
    for row in reversed(game["decisions"][max(0,index-40):index]):
        st=row["state"]
        if st["steps_left"]-s["steps_left"]>36 or st["possession"][0]==1 or st["mode"]!="normal":
            break
        if row.get("reply")=="w" and st["possession"]==[0,st["active"]]:
            recent=True
            break
    if recent:
        held=held_key(s)
        if held:
            receiver,rx,ry=receiver_on_heading(mx,my,targets,held,.24)
            if receiver in runners and min(hypot(x-rx,y-ry) for x,y in theirs)>.078:
                from tactical_context import lane_gap
                if lane_gap((mx,my),(rx,ry),theirs)>.057:
                    kick="p" if hypot(mx-rx,my-ry)<.32 else "l"
                    return f"A run was requested. @ faces an open onside teammate ahead. {kick}=pass into the run now | 6=carry and wait"
        return None
    if "pass now" in original or "play the forward pass" in original or near<cfg.get("space",.115):
        return None
    return "Our carrier has time. An onside teammate ahead has room to run beyond the defense. w=send a teammate on a forward run | 6=advance with the ball"


def messages(game,index):
    from player_context import messages_at
    features=game["features"].copy()
    keeper=features.pop("keeper_rush",None)
    attack=features.pop("attacking_run",None)
    if index:
        previous=game["decisions"][index-1]
        if previous.get("reply")=="w" and previous["state"]["possession"][0]==0:
            features.pop("defensive_switch",None)
    base=messages_at(dict(game,features=features),index)
    if keeper is not None:
        text=keeper_report(game["decisions"][index]["state"],keeper)
        if text:
            return [{"role":"system","content":game["system_prompt"]+"\n"+KEEPER_RULES},{"role":"user","content":text}]
    if attack is not None:
        text=run_report(game,index,attack,base)
        if text:
            return [{"role":"system","content":game["system_prompt"]+"\n"+RUN_RULES},{"role":"user","content":text}]
    return base
