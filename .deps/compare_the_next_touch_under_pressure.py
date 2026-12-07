"""Give a pressured receiver a fresh choice half a second after taking control."""
from math import dist

from first_touch_lanes import carrying_lanes
from outlet_pass_intent import pair
from pass_delivery_value import routes
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from reassess_speed_after_braking import reconsider as speed
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import UNIT
from shot_preparation import M,metres


GUIDE=("You control the receiver @ and attack right. You have kept the ball for half a second. "
       "Keep possession and progress when there is room. You can turn across a defender or use an open "
       "ground outlet. The projected receiver assumes you keep aiming that way until the physical kick. "
       "Choose one listed button."+BALANCED_SUFFIX)


def options(states,t,usual):
    s=states[t]
    n=s["active"]
    if t<6 or n<1 or usual not in (*UNIT,"5") or s["mode"]!="normal" or s["possession"]!=[0,n]:
        return
    if states[t-6]["possession"]==[0,n] or any(z["score"]!=s["score"] or z["mode"]!="normal" or
            z["possession"]!=[0,n] for z in states[t-5:t+1]):
        return
    old=next((z for z in reversed(states[max(0,t-35):t-5]) if z["mode"]!="normal" or
              z["score"]!=s["score"] or z["possession"][0]!=-1),None)
    if not old or old["mode"]!="normal" or old["score"]!=s["score"] or old["possession"][0]!=0 or old["possession"][1]==n:
        return
    rivals=[j for j,on in enumerate(s["theirs_active"]) if on]
    if not rivals:
        return
    me=metres(s["ours"][n])
    gap,opponent=min((dist(me,metres(s["theirs"][j])),j) for j in rivals)
    if gap>3:
        return
    head=held_key(s)
    course=head if usual=="5" else usual
    if head not in UNIT:
        return
    lanes=carrying_lanes(s,rivals)
    if course not in lanes:
        return
    def lane_label(k):
        z=lanes[k]
        return f'{KEY_TO_ACTION[k].replace("_"," ")}, projected opponent gap {z["room"]:.1f} m, progress {z["gain"]:+.1f} m'
    options={usual:("keep moving " if usual=="5" else "move ")+lane_label(course)}
    turns=[k for k,v in lanes.items() if k!=course and v["room"]>=lanes[course]["room"]+.75 and
           (v["gain"]>=0 or me[0]>-M+12)]
    if turns:
        turn=max(turns,key=lambda k:(min(5,lanes[k]["room"]),lanes[k]["gain"]))
        options[turn]="turn "+lane_label(turn)
    short=routes(s).get("p")
    if short and short["shirt"]>0 and not short["offside"]:
        lane,room=short["features"][10:12]
        if lane>=1.5 and room>=2.5:
            options["p"]=(f'ground pass, with this aim projected to #{short["shirt"]}, progress {short["gain"]:+.1f} m, '
                          f'opponent gap along pass {lane:.1f} m and at receiver {room:.1f} m')
    if len(options)==1:
        return
    moved=dist(me,metres(states[t-5]["ours"][n]))
    row=(f'@ #{n} took over from teammate #{old["possession"][1]} and moved {moved:.1f} m in 0.5 s. '
         f'Ball {M+me[0]:.1f} m from our goal line. Their #{opponent} is {gap:.1f} m from @. '
         f'Current aim {KEY_TO_ACTION[head].replace("_"," ")}. '+" | ".join(f'{k}={v}' for k,v in options.items()))
    return dict(menu=row,buttons=list(options),gap=gap,moved=moved,shirt=n)


def reconsider(game,t,usual,choose):
    key=speed(game,t,usual,choose)
    s=game["decisions"][t]["state"]
    if s["possession"]!=[0,s["active"]] or key not in (*UNIT,"5"):
        return key
    states=[r["state"] for r in game["decisions"][max(0,t-35):t+1]]
    offer=options(states,len(states)-1,key)
    if not offer:
        return key
    chosen=choose(pair(GUIDE,offer["menu"]))
    if chosen not in offer["buttons"]:
        raise ValueError("Unavailable reception action")
    game.setdefault("next_touch_choices",[]).append(dict(tick=t,original=key,key=chosen))
    return chosen
