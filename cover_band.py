"""Keep ordinary defensive footwork when it stays inside the player's unit."""
import re
from math import dist, hypot

from closest_presser import BACK, METRES, geometry, recent_switches
from contain_carrier import DIRECTION, safe_step
from danger_press import cover_route, danger
from passing_targets import held_key
from tactical_context import direction, xy


def ranked(game,index):
    from concession_risk import messages
    original=messages(game,index)
    keys=re.findall(r"(?:preference is |Alternative )(.?)=",original[-1]["content"])
    return original,keys


def permitted(key,s,f,target):
    me=xy(s["ours"][f["active"]])
    if key in ("x","R","D"):return True
    bearing=held_key(s) if key in ("r","5") else key
    if bearing is None:return key=="5"
    if bearing not in DIRECTION:return False
    dx,dy=DIRECTION[bearing];length=hypot(dx,dy)
    # Compare two metres of travel with the goalkeeper, the other backs and
    # the carrier fixed at their presently observed locations.
    step=2/METRES
    dest=(me[0]+step*dx/length,me[1]+step*dy/length)
    carrier=f["carrier"]
    closes=(dist(me,carrier)-dist(dest,carrier))*METRES
    if safe_step(key,s,me,carrier,target):
        return True
    role=f["role"]
    if f["flank"] and f["flank"]*dy<0 and (dest[1]-f["centre"])*METRES*f["flank"]<5:
        return False
    if role in BACK and dx>0 and (dest[0]-f["line"])*METRES>4:
        return False
    if role not in BACK and dx>0 and me[0]>carrier[0]:
        return False
    if closes>1.35 and f["gap"][f["active"]]<9:
        return False
    return (dist(dest,target)-dist(me,target))*METRES<1.15 or closes<=.4


def decision(game,index):
    rows=game["decisions"];s=rows[index]["state"];f=geometry(s)
    if f is None:return None,None
    original,keys=ranked(game,index)
    zone=danger(s,f["carrier"])
    cover,stop,_,assignment,target=cover_route(s,f)
    opts={}
    if not zone:
        allowed=[k for k in keys if permitted(k,s,f,target)]
        if keys and allowed==keys:
            return ("shape",{k:"ordinary movement inside our shape" for k in keys},original[-1]["content"]),original
        for k in allowed:opts[k]="track the play in shape"
        opts.setdefault(cover,assignment)
        opts.setdefault(stop,"hold the lane")
        text="Outside shooting and crossing danger. Keep our shape."
    else:
        active=f["active"]
        if active==f["closest"]:
            for k in keys:
                if k in DIRECTION or k in ("x","r","R","t","5"):opts[k]="play the duel"
            bx,by=f["carrier"];vx,vy=xy(s["theirs_direction"][s["possession"][1]])
            meet=direction((bx+2*vx,by+2*vy),xy(s["ours"][active]))
            opts.setdefault(meet,"press their next touch")
            text=f"Their carrier is in the {zone}. @ is closest."
        else:
            other=f["closest"];recent=recent_switches(rows,index,s)
            text=f"Their carrier is in the {zone}. #{other} is closest."
            if f["gap"][other]+1<f["gap"][active] and active not in recent and len(recent)<2:
                opts["w"]=f"request #{other} to press"
            for k in keys:
                if permitted(k,s,f,target):opts[k]="cover the passing lane"
        opts.setdefault(cover,assignment)
        if len(opts)<2:opts.setdefault(stop,"delay goal-side")
    cue=text+" "+" | ".join(f"{k}={v}" for k,v in opts.items())
    out=[dict(role="system",content=game["features"]["danger_press"]["system"]),dict(role="user",content=cue)]
    return (zone or "shape",opts,cue),out


def briefing(game,index):
    return decision(game,index)[0]


def messages(game,index):
    return decision(game,index)[1]
