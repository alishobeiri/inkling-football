"""Offer the outfielder a covering run when our keeper is already going toward the carrier."""
from math import dist

from outlet_pass_intent import pair
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from reassess_speed_after_braking import reconsider as speed
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import UNIT, projected
from shot_preparation import M, metres
from tactical_context import direction


GUIDE = ("You control the outfielder @ and defend the left goal. Our keeper is already coming toward "
         "the ball. You can keep your proposed movement or cover the open shooting lane behind him. "
         "Consider whether you can challenge the ball sooner, whether another defender covers that lane, "
         "and how far @ must run. A direction changes your held movement. Choose one listed button."
         + BALANCED_SUFFIX)


def closest_point(p, start, end):
    dx,dy=end[0]-start[0],end[1]-start[1]
    fraction=((p[0]-start[0])*dx+(p[1]-start[1])*dy)/max(.0001,dx*dx+dy*dy)
    fraction=max(0,min(1,fraction))
    return start[0]+fraction*dx,start[1]+fraction*dy


def advance(s):
    side,runner=s["possession"]
    n=s["active"]
    if (s["mode"]!="normal" or s["score"][1] or side!=1 or runner<1 or n<1 or
            not s["ours_active"][0] or s["ball"][2]>=1.5):
        return
    keeper=metres(s["ours"][0])
    attacker=metres(s["theirs"][runner])
    keeper_motion=metres(s["ours_direction"][0])
    me=metres(s["ours"][n])
    if not (4<=M+keeper[0]<=16 and keeper_motion[0]>=.14 and 0<M+attacker[0]<29 and
            abs(attacker[1])<21 and dist(keeper,attacker)<dist(me,attacker)+3):
        return
    if sum(v*(b-a) for v,b,a in zip(keeper_motion,attacker,keeper))<=0:
        return
    ball=projected(s,"theirs",runner,3)
    front=projected(s,"ours",0,3)
    end_x=min(front[0]-1,ball[0]-1)
    if end_x<=-M+1:
        return
    # Keep the target away from the goal line and behind the projected keeper.
    others=[projected(s,"ours",j,3) for j,on in enumerate(s["ours_active"]) if on and j not in (0,n)]
    routes=[]
    for y in (-3.66,3.66):
        post=(-M,y)
        def lane_point(x):
            return (x, y+(ball[1]-y)*(x+M)/(ball[0]+M))
        a,b=lane_point(-M+1),lane_point(end_x)
        target=closest_point(me,a,b)
        keeper_clearance=dist(front,closest_point(front,post,ball))
        teammate_clearance=min((dist(p,closest_point(p,a,b)) for p in others),default=100)
        routes.append((min(keeper_clearance,teammate_clearance),keeper_clearance,teammate_clearance,target,y))
    clearance,keeper_clearance,teammate_clearance,target,post=max(routes,key=lambda r:(r[0],-dist(me,r[3])))
    return dict(runner=runner,active=n,post=post,keeper_depth=M+keeper[0],keeper_gap=dist(keeper,attacker),
                gap=dist(me,attacker),clearance=clearance,keeper_clearance=keeper_clearance,
                teammate_clearance=teammate_clearance,target=target,target_gap=dist(me,target),
                heading=direction(target,me))


def opening(memory,t,s,usual):
    if t<memory.get("next",0):
        return
    a=advance(s)
    if a is None:
        return
    memory["next"]=t+50
    heading=a["heading"]
    text=None
    if (usual in (*UNIT,"5") and heading in UNIT and usual!=heading and
            (usual!="5" or held_key(s)!=heading) and a["target_gap"]>=1 and a["clearance"]>=1):
        post="upper" if a["post"]<0 else "lower"
        label="continue held movement" if usual=="5" else "move "+KEY_TO_ACTION[usual].replace("_"," ")
        choices=[f'{usual}={label}',f'{heading}=move {KEY_TO_ACTION[heading].replace("_"," ")} to cover the {post} post']
        if (t+s["active"])%2:
            choices.reverse()
        text=(f'Our keeper is {a["keeper_depth"]:.1f} m off his line, moving toward their #{a["runner"]}. '
              f'Keeper to runner {a["keeper_gap"]:.1f} m, @ #{a["active"]} to runner {a["gap"]:.1f} m. '
              f'In 0.3 s the {post}-post shot line projects {a["keeper_clearance"]:.1f} m from the keeper. '
              f'The closest other outfielder is {a["teammate_clearance"]:.1f} m from the part of that line '
              f'behind him. @ is {a["target_gap"]:.1f} m from that cover. '+" | ".join(choices))
    return dict(**a,menu=text)


def reconsider(game,t,usual,choose):
    key=speed(game,t,usual,choose)
    event=opening(game.setdefault("keeper_advance_memory",{}),t,game["decisions"][t]["state"],key)
    if not event or not event["menu"]:
        return key
    chosen=choose(pair(GUIDE,event["menu"]))
    if chosen not in (key,event["heading"]):
        raise ValueError("Unlisted keeper-cover input")
    game.setdefault("keeper_cover_choices",[]).append(dict(tick=t,original=key,key=chosen))
    return chosen
