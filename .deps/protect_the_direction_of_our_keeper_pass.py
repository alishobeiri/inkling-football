"""Let the model compare a keeper-targeted ground pass with retaining an outfield outlet."""
from math import dist

from defensive_switch import SWITCH_RULES
from offside_attempt import initial_request
from outlet_pass_intent import pair
from pass_release_routes import choice as winding_up, route
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from replay_the_two_ground_passes_to_our_keeper import outfield_options
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import UNIT
from shot_preparation import M,metres


SYSTEM=("You control @. Our goalkeeper is #0 and our goal is on the left. Read where a short pass will "
        "go if kicked on the shown heading. When @ is still close to a ball during a requested pass, a new "
        "direction can change the receiver before the kick leaves the foot. Consider a safe outfield option "
        "and the risk of being tackled while turning. Choose one listed button. "+SWITCH_RULES+BALANCED_SUFFIX)


def offer(game,t,key):
    rows=game["decisions"]
    s=rows[t]["state"]
    n=s["active"]
    if not n or s["score"][1] or s["mode"]!="normal":
        return
    ball=metres(s["ball"])
    keeper=metres(s["ours"][0])
    if not 0 < M+ball[0] <= 35 or M+keeper[0] > 7 or abs(keeper[1]) > 10:
        return
    aim=held_key(s)
    keeper_text=f'Our keeper stands {M+keeper[0]:.1f} m off the goal line, {abs(keeper[1]):.1f} m from centre. '
    previous=game.get("keeper_outlet_turn")
    if (previous and t==previous["tick"]+1 and n==previous["passer"] and s["possession"]==[0,n] and
        aim==previous["direction"] and key!="p"):
        outlet=route(s,aim,"p")
        if outlet and outlet["shirt"] and not outlet["offside"] and outlet["lane"]>=1.5:
            return ("after_turn",f'@ #{n} turned to face an outfield option. Short pass currently projects to our '
                    f'#{outlet["shirt"]}, with {outlet["lane"]:.1f} m clearance from the nearest interception. '
                    f'{key}=continue {KEY_TO_ACTION.get(key,key).replace("_"," ")} | p=short pass on this heading', "p")
    if key=="p" and aim in UNIT and initial_request(rows,t):
        target=route(s,aim,"p")
        if target and target["shirt"]==0:
            options=outfield_options(s)
            if options:
                _,turn,who=options[0]
                outlet=route(s,turn,"p")
                pressure=min(dist(metres(s["ours"][n]),metres(p)) for i,p in enumerate(s["theirs"]) if s["theirs_active"][i])
                return ("before_pass",keeper_text+f'@ #{n} has the ball {M+ball[0]:.1f} m from our goal line. '
                        f'The closest opponent is {pressure:.1f} m away. The current short pass projects back to #0. '
                        f'An outfield short pass after turning projects to #{who}, {outlet["gain"]:+.1f} m upfield, '
                        f'with {outlet["lane"]:.1f} m lane clearance and {outlet["room"]:.1f} m at the receiver. '
                        f'p=pass toward keeper now | {turn}=turn {KEY_TO_ACTION[turn].replace("_"," ")} toward the outfield pass',turn)
    if key in ("7","4","1","5") and (decision:=winding_up(rows,t,key)):
        description,tag=decision
        if tag["receiver"] and tag["other_receiver"]==0 and rows[tag["request"]]["reply"]=="p":
            kept=held_key(rows[tag["request"]]["state"])
            return "during_windup", keeper_text+description, kept


def reconsider(game,t,usual,choose):
    result=offer(game,t,usual)
    if result is None:
        return usual
    phase,text,alternate=result
    key=choose(pair(SYSTEM,text))
    if key not in (usual,alternate):
        raise ValueError("Unlisted ground outlet button")
    s=game["decisions"][t]["state"]
    if phase=="before_pass" and key==alternate:
        game["keeper_outlet_turn"]=dict(tick=t,passer=s["active"],direction=key)
    game.setdefault("keeper_outlet_reads",[]).append(dict(tick=t,phase=phase,usual=usual,chosen=key))
    return key
