"""Project the receiver and defensive line through the observed wind-up of a pass."""
from concession_risk import messages as ranked
from decision_menu import options as field_options
from onside_passing import POWER,margin
from passing_targets import held_key,receivers,receiver_on_heading
from player_context import KEY_TO_ACTION


def projection(s,n,ticks):
    xs=[p[0]+ticks*v[0] for p,v,on in zip(s["theirs"],s["theirs_direction"],s["theirs_active"]) if on]
    line=max(0,sorted(xs)[-2],s["ball"][0]+ticks*s["ours_direction"][s["active"]][0])
    return (s["ours"][n][0]+ticks*s["ours_direction"][n][0]-line)*54.4


def pass_read(rows,i,key):
    s=rows[i]["state"]
    if (key not in POWER or not s["active"] or s["mode"]!="normal" or
            s["possession"]!=[0,s["active"]] or not (head:=held_key(s))):
        return None
    opts=receivers(s,rows[i-1]["state"] if i else None)
    n=receiver_on_heading(*opts,head,POWER[key])[0]
    if not n or s["ours"][n][0]<.015:
        return None
    return n,margin(s,n),head


def briefing(game,i):
    rows=game["decisions"]
    s=rows[i]["state"]
    if not s["active"] or s["mode"]!="normal" or s["possession"]!=[0,s["active"]] or not held_key(s):
        return None
    key=ranked(game,i)[-1]["content"].split("preference is ")[1][0]
    candidate=pass_read(rows,i,key)
    if not candidate:
        return None
    n,now,head=candidate
    cfg=game["features"]["moving_offside"]
    projected=projection(s,n,cfg["ticks"][key])
    if not -5<=now<=cfg.get("maximum_now",0) or projected<cfg["threshold"]:
        return None
    carry=next((k for k,v in field_options(s)[1] if v=="carry through open lane"),None)
    if not carry:
        return None
    if carry==head:
        carry="5"
    movement="keep carrying" if carry=="5" else "carry "+KEY_TO_ACTION[carry].replace("_"," ")+" into space"
    if cfg.get("contact_first"):
        text=("At kick contact your likely receiver projects beyond the offside line. "
              "There is a clear carrying lane while the run resets. "+
              f"{key}={KEY_TO_ACTION[key].replace('_',' ')} to the runner projected offside | {carry}={movement}")
    else:
        text=("Your likely receiver is onside now. At the expected time of contact, the runner's motion and "
              "the moving defensive line put them beyond it. "+
              f"{carry}={movement} | {key}={KEY_TO_ACTION[key].replace('_',' ')} toward the runner")
    return [dict(role="system",content=cfg["system"]),dict(role="user",content=text)],dict(target=n,pass_key=key,carry=carry)


def messages(game,i):
    cue=briefing(game,i)
    return cue[0] if cue else None
