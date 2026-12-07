"""Compare the planned steering input with one adjacent heading during a requested ground pass."""
from math import dist

from fit_short_pass_interception_risk import features, predict
from offside_attempt import initial_request
from outlet_pass_intent import pair
from pass_release_direction import near_passer
from pass_release_routes import route
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import UNIT
from shot_preparation import M,metres
from tactical_context import KEYS


GUIDE=("You control @. A short pass was requested 0.2 seconds ago. You can steer before the kicking foot "
       "makes contact. Each option gives the projected receiver and an estimate of the risk that the opponent "
       "touches the pass first. The estimate was learned from physical touches. Consider forward progress, "
       "turning under pressure and risk to our left goal. Choose the next button."+BALANCED_SUFFIX)


def offer(rows,i,key,model):
    if i<2 or key not in (*UNIT,"5"):
        return
    t=i-2
    request=rows[t]
    start,s=request["state"],rows[i]["state"]
    n=start["active"]
    depth=M+metres(start["ball"])[0]
    if (request["reply"]!="p" or not n or start["score"][1] or not 0<depth<=35
        or not initial_request(rows,t) or s["score"]!=start["score"]
        or not all(near_passer(rows[j]["state"],n) for j in range(t,i+1))
        or rows[t+1]["reply"] not in (*UNIT,"5")):
        return
    initial=held_key(start)
    usual=held_key(s) if key=="5" else key
    if initial not in UNIT or usual not in UNIT:
        return
    def option(heading):
        r=route(s,heading,"p")
        if not r:
            return
        x=features(s,r["shirt"],heading!=initial)
        risk=predict(model,dict(x=x,crowded=False))[2]
        return dict(**r,heading=heading,risk=risk)
    original=option(usual)
    if not original:
        return
    idx=KEYS.index(usual)
    adjacent=[option(KEYS[(idx+d)%len(KEYS)]) for d in (-1,1)]
    candidates=[v for v in adjacent if v and v["shirt"] not in (0,original["shirt"]) and not v["offside"]
                and v["gain"]>=-3 and v["risk"]<=original["risk"]-.10]
    if not candidates:
        return
    alternate=min(candidates,key=lambda v:(v["risk"],-v["gain"]))
    def label(k,r):
        action=KEY_TO_ACTION[k].replace("_"," ")
        return (f'{k}={action}, projected #{r["shirt"]}, {r["gain"]:+.0f} m upfield, '
                f'{100*r["risk"]:.0f}% estimated opponent-first risk')
    pressure=min(dist(metres(p),metres(s["ours"][n])) for j,p in enumerate(s["theirs"]) if s["theirs_active"][j])
    choices=[label(key,original),label(alternate["heading"],alternate)]
    if (s["steps_left"]+n)%2:
        choices.reverse()
    text=f'@ #{n}, {depth:.0f} m from our goal at the request, nearest opponent now {pressure:.1f} m. '+" | ".join(choices)
    return dict(usual=key,other=alternate["heading"],text=text,original=original,alternate=alternate)


def reconsider(game,t,usual,choose,model):
    o=offer(game["decisions"],t,usual,model)
    if not o:
        return usual
    key=choose(pair(GUIDE,o["text"]))
    if key not in (usual,o["other"]):
        raise ValueError("Unlisted pass-direction button")
    return key
