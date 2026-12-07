"""Give the controlled outfielder a two-decision choice on an opposing long free kick."""
from math import dist

from defensive_switch import SWITCH_RULES
from phase_controls import keys_for
from restart_flight import flight_features, opposing
from sampling_protocol import DELIBERATION, MENU_SUFFIX
from short_pass_projection import projected
from shot_preparation import metres
from tactical_context import direction

SYSTEM=("You control one outfielder, marked @. Our goal is on the left. The opponent has taken "
        "a long free kick. A direction moves @ and can influence a subsequent switch. Keep control "
        "if @ can reach the ball; if another outfielder has a better route, aim then consider switching. "
        "Leave the keeper covering goal when an outfielder can get there. "+SWITCH_RULES+" "+DELIBERATION+MENU_SUFFIX)
LABELS=keys_for(False,True)


def release(rows,i):
    if i<1:
        return False
    s=rows[i]["state"];prev=rows[i-1]["state"]
    return (s["mode"]=="normal" and s["active"]!=0 and s["possession"]==[-1,-1] and
            s["score"]==prev["score"] and s["ball_direction"][0]<-.01 and opposing(prev))


def estimate(rows,i,model):
    s=rows[i]["state"];ball=metres(s["ball"]);v=metres(s["ball_direction"])
    aim_at=(ball[0]+10*v[0],ball[1]+10*v[1])
    if model["name"]=="one_second":
        return aim_at,aim_at
    _,_,features=flight_features(rows,i,i-1)
    if model["name"]=="physics":
        return (ball[0]+features[1],ball[1]+features[2]),aim_at
    dx,dy=[sum(a*b for a,b in zip(line,features,strict=True)) for line in model["weights"]]
    return (ball[0]+dx,ball[1]+dy),aim_at


def choice(rows,i,key,cfg):
    s=rows[i]["state"];n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[-1,-1]:
        return
    if release(rows,i):
        start=i
    elif i>=2 and (last:=rows[i-1].get("target_comparison",{})).get("restart_switch")=="start":
        if (rows[i-1].get("reply")!=last["aim"] or rows[i-1]["state"]["active"]!=n or
                rows[i-1]["state"]["score"]!=s["score"]):
            return
        start=i-1
    else:
        return
    point,aim_at=estimate(rows,start,cfg["flight"])
    aim=direction(aim_at,metres(rows[start]["state"]["ours"][n]))
    if aim=="5":
        return
    gaps={shirt:dist(projected(s,"ours",shirt,3),point) for shirt,on in enumerate(s["ours_active"]) if shirt and on}
    other=min((k for k in gaps if k!=n),key=gaps.get)
    keeper=dist(projected(s,"ours",0,3),point)
    rival=min(dist(projected(s,"theirs",j,3),point) for j,on in enumerate(s["theirs_active"]) if on)
    if start==i:
        phase="start"
        buttons={key:LABELS[key].replace("_"," "), aim:LABELS[aim].replace("_"," ")+" toward the incoming ball"}
        buttons["w"]="switch now"
        if cfg.get("only_better_route") and gaps[n]<gaps[other]+3:
            return
    else:
        phase="after_aim"
        buttons={key:LABELS[key].replace("_"," "),"w":"switch with the chosen direction held"}
        if len(buttons)<2:
            return
    prefix="Their free kick is in flight." if phase=="start" else "You aimed toward the ball on the previous tick."
    text=(f"{prefix} At the estimated reception point @ #{n} is {gaps[n]:.0f} m away, "
          f"our #{other} {gaps[other]:.0f} m, their nearest runner {rival:.0f} m and our keeper "
          f"{keeper:.0f} m. ")
    order=sorted(buttons, reverse=bool(s["steps_left"]%2))
    text+=" | ".join(f"{k}={buttons[k]}" for k in order)
    return text,dict(restart_switch=phase,original=key,aim=aim,other=other)
