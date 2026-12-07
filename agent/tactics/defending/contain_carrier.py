"""Stay goal-side at a playable distance and travel with the defensive line."""
from math import dist, hypot, sqrt
import re

from closest_presser import BACK, METRES, geometry
from danger_press import briefing as zone_briefing, cover_route, danger
from passing_targets import held_key
from tactical_context import direction, xy

DIRECTION={"1":(-1,1),"2":(0,1),"3":(1,1),"4":(-1,0),
           "6":(1,0),"7":(-1,-1),"8":(0,-1),"9":(1,-1)}


def safe_step(key,s,me,carrier,cover):
    stop="x" if held_key(s) else "5"
    if key in ("x",stop) and (key!="5" or not held_key(s)):
        return True
    bearing=held_key(s) if key in ("r","R","5") else key
    if bearing not in DIRECTION:
        return False
    dx,dy=DIRECTION[bearing];scale=.018/hypot(dx,dy)
    nxt=(me[0]+dx*scale,me[1]+dy*scale)
    advance=(dist(me,carrier)-dist(nxt,carrier))*METRES
    loss=(dist(nxt,cover)-dist(me,cover))*METRES
    # A covering midfielder can intercept in front of the line. Closer than
    # four metres, do not encourage a direct approach from a safe area.
    return loss<=.15 and (advance<=.25 or advance<=.65 and dist(nxt,carrier)*METRES>=4)


def briefing(game,index):
    from concession_risk import messages as usual
    rows=game["decisions"];s=rows[index]["state"];f=geometry(s)
    if f is None:return None
    if danger(s,f["carrier"]):
        return zone_briefing(game,index)
    cover,stop,gap,assignment,anchor=cover_route(s,f)
    active=f["active"];role=f["role"];mx,my=xy(s["ours"][active]);me=(mx,my)
    carrier=f["carrier"];bx,by=carrier
    # The closest player delays four to six metres goal-side, within reach of
    # the rest of the unit. A fullback can contain without crossing the centre.
    near=f["closest"]==active and f["gap"][active]<13
    if near:
        ux,uy=xy(s["theirs_direction"][s["possession"][1]])
        reach=.09;length=max(.04,hypot(1+bx,by))
        tx=bx+2*ux-reach*(1+bx)/length;ty=by+2*uy-reach*by/length
        if role in BACK:
            tx=max(f["line"]-.07,min(f["line"]+.07,tx))
            if f["flank"]:
                ty=f["centre"]+f["flank"]*max(.09,f["flank"]*(ty-f["centre"]))
        else:
            tx=max(f["line"]+.03,min(f["line"]+.31,tx))
        target=(tx,ty)
        gap=dist(me,target)*METRES
        vx,vy=xy(s["ours_direction"][active])
        cover=direction(target,(mx+2*vx,my+2*vy)) if gap>1.5 else stop
        cover=stop if cover=="5" else cover
        assignment="stay goal-side and contain"
    else:
        target=anchor
    base=usual(game,index)[-1]["content"]
    candidates=re.findall(r"(?:preference is |Alternative )(.?)=",base)
    opts={}
    for k in candidates:
        if safe_step(k,s,me,carrier,target):
            opts[k]="track the play in shape"
            break
    opts.setdefault(cover,assignment)
    opts.setdefault(stop,"hold the lane")
    vicinity="You are the nearest defender." if near else "A teammate can contain the ball." if f["closest"]!=active else "The carrier is distant."
    text=f"Outside shooting and crossing danger. {vicinity} "+" | ".join(f"{k}={v}" for k,v in opts.items())
    return "shape",opts,text


def messages(game,index):
    cue=briefing(game,index)
    if cue is None:return None
    return [dict(role="system",content=game["features"]["danger_press"]["system"]),
            dict(role="user",content=cue[2])]
