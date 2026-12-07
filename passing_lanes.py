"""Describe actual passing options when the carrier is pressed outside the attacking third."""
from math import hypot
import numpy as np
from passing_targets import held_key, receiver_on_heading
from tactical_context import KEYS, lane_gap, xy


def options(s):
    n = s["active"]
    if n == 0 or s["possession"] != [0,n] or s["mode"] != "normal":
        return []
    x,y = xy(s["ours"][n])
    if not -.75 < x < .55:
        return []
    opponents = [(xy(p),xy(v)) for p,v,on in zip(s["theirs"],s["theirs_direction"],s["theirs_active"]) if on]
    pressure = min(hypot(x-a,y-b) for (a,b),v in opponents) * 54.4
    if pressure > 7 or len(opponents) < 2:
        return []
    offside = max(0,s["ball"][0],sorted(a for (a,b),v in opponents)[-2])
    targets = []
    for i,(p,v,on) in enumerate(zip(s["ours"],s["ours_direction"],s["ours_active"])):
        if on and i != n:
            a,b = xy(p)
            da,db = xy(v)
            targets.append((i,a+4*da,b+4*db))
    if not targets:
        return []
    held = held_key(s)
    results = []
    for kick,power in (("p",.16),("l",.38),("h",.44)):
        best = None
        for aim in KEYS:
            i,a,b = receiver_on_heading(x,y,targets,aim,power)
            dist = hypot(a-x,b-y)
            if (not i or s["ours"][i][0]>offside+.002 or not .08<dist<.72
                    or a < -.78 or a-x < -.25):
                continue
            physical = dist*54.4
            if (kick=="p" and physical>23) or (kick=="h" and physical<12):
                continue
            positions = [(ox+3*vx,oy+3*vy) for (ox,oy),(vx,vy) in opponents]
            release = min(hypot(a-ox,b-oy) for ox,oy in positions)*54.4
            lane = min(.40,lane_gap((x,y),(a,b),positions))*54.4
            forward = (a-x)*54.4
            room = min(14,release)
            clearance = min(12,lane)
            value = (.7*room + (.17 if kick=="h" else .8)*clearance
                     + .16*forward - .16*abs(physical-power*54.4) + (aim==held)*1.2)
            if best is None or value>best[0]:
                facts = dict(ball_x=x,width=abs(y),pressure=pressure,distance=physical,progress=forward,
                             lane=lane,room=release,aim_held=aim==held,near_touchline=abs(b)>.48,
                             switch_side=b*y<0 and abs(b-y)>.30)
                best = value,dict(kick=kick,aim=aim,receiver=i,facts=facts)
        if best is not None:
            results.append(best[1])
    return results


def predictors(plan):
    f=plan["facts"]
    v=[f[name] for name in ("ball_x","width","pressure","distance","progress","lane","room",
                            "aim_held","near_touchline","switch_side")]
    kind=np.array([plan["kick"]==k for k in ("p","l","h")],dtype=np.float32)
    return np.r_[v,kind,(kind[:,None]*v).ravel()]


def forecasts(plan,model):
    x=(predictors(plan)-model["mean"])/model["scale"]
    logits=np.clip(x@model["coef"].T+model["intercept"],-30,30)
    return 1/(1+np.exp(-logits))


def select(plans,model,completion,risk):
    eligible=[]
    for p in plans:
        receipt,opponent_deep=forecasts(p,model)
        if receipt>=completion and opponent_deep<=risk:
            value=receipt-.8*opponent_deep+.003*np.clip(p["facts"]["progress"],-10,22)
            eligible.append((value,p,receipt,opponent_deep))
    return max(eligible,key=lambda item:item[0])[1:] if eligible else None
