"""Identify an available one-touch outlet, safe clearance or challenge before a contested reception."""
from math import dist

from pass_release_routes import route
from shot_preparation import metres


def options(s, f):
    actions={}
    if f["side"]==-1 and f["head"]:
        for key in ("p","h"):
            if key=="h" and f["head"] not in "369":
                continue
            target=route(s,f["head"],key)
            if not target or target["offside"] or target["shirt"]<=0:
                continue
            if key=="p" and (target["lane"]<1.75 or target["room"]<2.5):
                continue
            if key=="h" and (target["gain"]<8 or f["depth"]>34):
                continue
            actions[key]=dict(receiver=target["shirt"],lane=target["lane"],room=target["room"],gain=target["gain"])
    if f["side"]==1 and f["carrier"]==f["rival"] and f["gap"]<2.7:
        if f["depth"]>20 or abs(f["ball"][1])>23:
            nearest=min((dist(metres(p), f["ball"]) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"]))
                         if j not in (0,f["shirt"]) and on),default=99)
            if nearest>=f["gap"]:
                actions["t"]={}
    if f["sprint"] and f["gap"]<3 and f["time"]<=3:
        actions["R"]={}
    return actions


from sampling_protocol import MENU_SUFFIX

SYSTEM = ("You control the outfielder marked @. Our goal is left. You are about to contest a low ball. "
          "Protect the lead. Decide whether an early button can secure the next touch before the opponent "
          "recovers, or whether to keep moving. Choose one displayed button."+MENU_SUFFIX)


def choice(rows,i,key,cfg):
    from lead_reception import NAMES,read
    if key not in NAMES:
        return
    state=rows[i]["state"];f=read(state)
    if not f or any(r.get("lead_contact") for r in rows[max(0,i-17):i]):
        return
    k=cfg["button"];region=cfg["region"]
    if not (region=="all" or region=="within_2m" and f["gap"]<=2 or region=="tight_rival" and f["pressure"]<=1.5
            or region=="outside_box" and f["depth"]>=17 or region=="our_box" and f["depth"]<17):
        return
    available=options(state,f)
    if k not in available:
        return
    detail=available[k]
    if k in ("p","h"):
        description=(("short pass" if k=="p" else "forward clearance")+f" toward #{detail['receiver']}, "
                     f"{detail['gain']:+.0f} m upfield, lane {detail['lane']:.1f} m, receiver room {detail['room']:.1f} m")
    elif k=="t":
        description="slide to the ball now; a late tackle risks a foul"
    else:
        description="release sprint before contact and shorten the next touch"
    menu=[f"{key}=continue moving {NAMES[key]}",f"{k}={description}"]
    if (state["steps_left"]+f["shirt"])%2:menu.reverse()
    possession="Loose ball" if f["side"]==-1 else f"Their #{f['carrier']} carries"
    return (f"{possession}. Leading {state['score'][0]}-0. @ #{f['shirt']} is {f['gap']:.1f} m from the ball, "
            f"{f['depth']:.0f} m from our goal line. Rival #{f['rival']} is projected {f['pressure']:.1f} m "
            f"from the contact point in {f['time']/10:.1f} s. "+" | ".join(menu),
            dict(original=key,move=k,rival=f["rival"],phase=f["side"]))
