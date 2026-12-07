"""Offer single-player shot coverage when a carrier is preparing to shoot."""
from math import dist,hypot
import numpy as np
from defensive_switch import SWITCH_RULES
from phase_controls import keys_for,options
from sampling_protocol import MENU_SUFFIX
from shot_preparation import M,facts,metres
from tactical_context import direction

SYSTEM=("You defend the left goal with @. Their ball carrier is in a position where a shot often "
        "comes in the next second. Get a defender between the ball and goal. "
        "Only slide for a reachable ball from the front or side. Choose one displayed button."+MENU_SUFFIX)

def system_for_options(base,buttons):
    if "w" in buttons:return base.removesuffix(MENU_SUFFIX)+"\n"+SWITCH_RULES+MENU_SUFFIX
    return base

def threat(rows,i,model):
    f=facts(rows,i)
    if f is None:return False
    w=np.asarray(model["weights"]);x=np.clip((np.asarray(f)-model["mean"])/model["scale"],-6,6)
    return float(x@w[1:]+w[0])>=model["cut"]

def options_at(s,key,controls,allow_switch=True):
    n=s["active"];r=s["possession"][1];ball=metres(s["ball"]);bx,by=ball
    rx,ry=metres(s["theirs"][r]);u,v=metres(s["theirs_direction"][r]);mx,my=metres(s["ours"][n]);mu,mv=metres(s["ours_direction"][n])
    shooter=(rx+2*u,ry+2*v);sx,sy=shooter
    dx,dy=-M-sx,-sy;d=max(.1,hypot(dx,dy));gx,gy=dx/d,dy/d
    along=(mx-sx)*gx+(my-sy)*gy
    depth=max(1.3,min(5,along));tx,ty=sx+gx*depth,sy+gy*depth
    me_dist=dist((mx,my),(tx,ty))
    guard=direction(((tx-mx-1.5*mu)/M,(ty-my-1.5*mv)/M),(0,0))
    gap,shirt=min((dist(metres(p),(tx,ty)),j) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if j and on)
    labels={};aim=None
    if allow_switch and shirt!=n and me_dist>7.0 and gap+3.0<me_dist and gap<5.0:
        labels["w"]=f"request a switch, #{shirt} is closer to the shooting lane"
    if guard!="5" and me_dist>.65:
        labels[guard]=f"step across the shooting lane with #{n}";aim=guard
    elif me_dist<1.5 and any(controls.get(z) in s["sticky"] for z in "12346789"):
        labels["x"]="release direction and hold the shooting lane";aim="x"
    # Do not suggest a slide through the carrier from behind.
    ball_gap=dist((mx,my),ball)
    front=(mx-rx)*gx+(my-ry)*gy
    if front>=-.15 and ball_gap<2.6 and dist((mx+mu,my+mv),(bx,by))<3 and s["ball"][2]<.65:
        labels["t"]="attempt to block the shot with a slide"
    labels.setdefault(key,controls[key].replace("_"," "))
    if len(labels)==1:return None
    text=f"Their #{r} may shoot within a second. You control #{n}. "+" | ".join(f"{k}={v}" for k,v in labels.items())
    return dict(text=text,aim=aim,carrier=r,shirt=n,key=key,options=list(labels))


def check(game,i,key):
    rows=game["decisions"];s=rows[i]["state"];cfg=game["features"]["predicted_shot_defense"]
    if not threat(rows,i,cfg["forecast"]):return None,None
    carrier=s["possession"][1]
    last=next((j for j in range(i-1,max(-1,i-18),-1)
               if rows[j].get("shot_check",{}).get("opened_for")==carrier),None)
    controls=keys_for(*options(game["features"]))
    if last is None:
        cue=options_at(s,key,controls)
        return cue,dict(opened_for=carrier,original=key,offered=bool(cue))
    if i-last>5:return None,None
    start=rows[last];meta=start["shot_check"]
    if not meta["offered"] or start["reply"] in (meta["original"],"t"):return None,None
    if any(r["state"]["mode"]!="normal" or r["state"]["score"]!=start["state"]["score"]
           or r["state"]["possession"]!=[1,carrier] for r in rows[last+1:i+1]):return None,None
    if any(r["reply"]=="t" for r in rows[last:i]):return None,None
    cue=options_at(s,key,controls,False)
    return (cue,dict(follows=last,original=key,offered=True)) if cue else (None,None)


def messages(game,i):
    meta=game["decisions"][i].get("shot_check")
    if meta and meta["offered"]:
        cue,expected=check(game,i,meta["original"])
        assert expected==meta and cue
        return [dict(role="system",content=system_for_options(game["features"]["predicted_shot_defense"]["system"],cue["options"])),
                dict(role="user",content=cue["text"])]


def decide(game,i,choose):
    from protect_lead_pass import decide as usual
    fs=game["features"].copy();cfg=fs.pop("predicted_shot_defense")
    key=usual(dict(game,features=fs),i,choose)
    cue,meta=check(game,i,key)
    if meta:game["decisions"][i]["shot_check"]=meta
    if cue:return choose([dict(role="system",content=system_for_options(cfg["system"],cue["options"])),dict(role="user",content=cue["text"])])
    return key

