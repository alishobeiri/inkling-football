"""Show comparable recipients, space and interception risk for two pending pass headings."""
from math import dist

from moving_offside import projection
from onside_passing import POWER, margin
from pass_release_direction import direction_choice
from passing_targets import held_key
from player_context import KEY_TO_ACTION, ROLES
from short_pass_projection import projected, ranked_receivers
from shot_preparation import metres


def route(state, heading, button):
    ranked=ranked_receivers(state,heading,4,54.4*POWER[button])
    if not ranked:return
    shirt=ranked[0][1]
    return for_receiver(state,shirt,button)


def for_receiver(state,shirt,button):
    origin=metres(state["ball"])
    target=projected(state,"ours",shirt,4)
    dx,dy=target[0]-origin[0],target[1]-origin[1]
    length=dist(origin,target)
    if length<1:return
    opponents=[j for j,on in enumerate(state["theirs_active"]) if on]
    # Approximate the time the ball reaches each part of its route; all inputs are observed before contact.
    travel=min(20,length/(1.6 if button=="p" else 2.3))
    lane=100.
    for fraction in (.15,.35,.55,.75,.95):
        point=(origin[0]+fraction*dx,origin[1]+fraction*dy)
        ticks=2+fraction*travel
        lane=min(lane,min(dist(point,projected(state,"theirs",j,ticks)) for j in opponents))
    room=min(dist(target,projected(state,"theirs",j,2+travel)) for j in opponents)
    return dict(shirt=shirt,role=ROLES[state["ours_roles"][shirt]],gain=dx,lane=lane,room=room,
                offside=max(margin(state,shirt),projection(state,shirt,4))>0)


def description(heading, r):
    return (f"{heading}={KEY_TO_ACTION[heading].replace('_',' ')} toward #{r['shirt']} ({r['role']}), "
            f"{r['gain']:+.0f} m upfield, defender {r['lane']:.0f} m from path and {r['room']:.0f} m from receiver"
            + (", offside risk" if r["offside"] else ""))


def choice(rows,i,key):
    original=direction_choice(rows,i,key,"ground")
    if not original:return
    tag=original[1]
    t=tag["request"];request=rows[t];s=rows[i]["state"]
    aim=held_key(request["state"])
    other=held_key(s) if key=="5" else key
    if not other or other==aim:return
    a=route(s,aim,request["reply"]);b=route(s,other,request["reply"])
    if not a or not b or a["shirt"]==b["shirt"]:return
    first=description(aim,a);second=description(other,b)
    if key=="5":
        second=second.replace(other+"=",key+"=continue ",1)
    options=(first,second) if (s["steps_left"]+s["active"])%2 else (second,first)
    text=(f"@ #{s['active']} in our half, score {s['score'][0]}-{s['score'][1]}. "
          f"Ground pass requested {(i-t)/10:.1f} s ago. If contact is still pending, "
          "these are the likely receivers and projected defender distances for each heading. "
          + " | ".join(options))
    return text,dict(original=key,request=t,receiver=a["shirt"],other_receiver=b["shirt"])
