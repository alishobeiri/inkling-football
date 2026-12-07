"""Describe one presser in shooting or crossing range and defensive shape elsewhere."""
from math import dist

from closest_presser import BACK, METRES, geometry, recent_switches
from passing_targets import held_key
from tactical_context import direction, xy

GUIDE=("Press with one player only where the carrier can shoot or deliver a dangerous cross. "
       "Switch to the closest outfielder if you need him. Everybody else protects the goal, "
       "the cutback or the space in front of the back line. Outside danger let the carrier "
       "have the ball. Move with the defensive unit, keep the fullbacks connected and recover "
       "goal-side with midfielders. Reassess after every native button.")


def danger(s, carrier):
    depth=(1+carrier[0])*METRES
    width=abs(carrier[1])*METRES
    if depth<=16.5 and width<=20.2:
        return "penalty area"
    if depth<=24 and width<=13:
        return "central shooting range"
    if depth<=13 and width>20.2:
        owner=s["possession"][1]
        for i,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])):
            if i not in (0,owner) and on and (1+p[0])*METRES<=19 and abs(p[1])*83.6<=14:
                return "byline with a central runner"
    return None


def cover_route(s,f):
    active,role=f["active"],f["role"]
    bx,by=f["carrier"];mx,my=xy(s["ours"][active]);vx,vy=xy(s["ours_direction"][active])
    line,centre=f["line"],f["centre"]
    if role in BACK:
        tx=line
        # Let the whole block shift with the carrier. Use the other backs
        # as the reference so the active defender cannot move its own target.
        shift=max(-.09,min(.09,(by-centre)*.35))
        if f["flank"]:
            ty=centre+shift+f["flank"]*.22
            label="stay connected on our flank"
        else:
            partners=[xy(p)[1] for i,p in enumerate(s["ours"]) if i!=active and
                      s["ours_active"][i] and s["ours_roles"][i]==1]
            sign=(1 if my>=centre else -1)
            ty=centre+shift+(sign*.15 if partners else 0)
            label="keep the centre-backs in line"
    else:
        # Screen nearer goal as the ball approaches. The forward screens the
        # outlet into midfield; the midfield unit stays nearer to the backs.
        tx=max(line+.03,min(line+(.29 if role==9 else .15),bx-.06))
        lane=by*(1+tx)/max(.10,1+bx)
        if role in (6,7):
            lane=centre+(-.18 if role==6 else .18)+.3*(lane-centre)
        ty=lane
        label="screen the pass into midfield" if role==9 else "screen in front of our backs"
    target=(max(-.97,min(.92,tx)),max(-.56,min(.56,ty)))
    gap=dist((mx,my),target)*METRES
    stop="x" if held_key(s) else "5"
    key=direction(target,(mx+2*vx,my+2*vy)) if gap>1.8 else stop
    return (stop if key=="5" else key),stop,gap,label,target


def briefing(game,index):
    rows=game["decisions"];s=rows[index]["state"];f=geometry(s)
    if f is None:
        return None
    active,role=f["active"],f["role"]
    zone=danger(s,f["carrier"])
    cover,stop,gap,assignment,_=cover_route(s,f)
    unit="back" if role in BACK else "forward" if role==9 else "midfielder"
    opts={}
    if zone:
        closest=f["closest"]
        if closest==active:
            bx,by=f["carrier"];dx,dy=xy(s["theirs_direction"][s["possession"][1]])
            mx,my=xy(s["ours"][active]);vx,vy=xy(s["ours_direction"][active])
            meet=direction((bx+2*dx,by+2*dy),(mx+vx,my+vy))
            support="A teammate covers behind." if f["support"] else "The lane behind @ is open."
            text=f"Their carrier is in the {zone}. @ is closest. {support}"
            opts[meet]="press their next touch" if meet!="5" else "contest their touch in place"
            opts.setdefault(cover,assignment)
            if meet==cover:
                opts.setdefault(stop,"delay goal-side")
        else:
            other=closest
            text=f"Their carrier is in the {zone}. Teammate #{other} is closest. @ is a {unit}."
            recent=recent_switches(rows,index,s)
            if active not in recent and len(recent)<2 and f["gap"][other]<14:
                opts["w"]=f"request a switch to the closest presser"
            opts[cover]="protect the cutback" if zone.startswith("byline") else assignment
            opts.setdefault(stop,"hold position")
    else:
        text=f"Their carrier is outside shooting and dangerous crossing range. @ is a {unit}."
        if gap<=1.8:
            text+=" @ is in position."
            opts[stop]="hold the line here"
            if "sprint" in s["sticky"]:
                opts["R"]="ease off sprint"
        else:
            text+=" @ is outside the covering position." if gap>4 else " The line is shifting."
            opts[cover]=assignment
            opts.setdefault(stop,"hold here")
            if held_key(s)==cover and gap>5 and "sprint" not in s["sticky"]:
                opts["r"]="accelerate back into shape"
    return zone or "shape",opts,text+" "+" | ".join(f"{k}={v}" for k,v in opts.items())


def messages(game,index):
    cue=briefing(game,index)
    if cue is None:
        return None
    return [dict(role="system",content=game["features"]["danger_press"]["system"]),
            dict(role="user",content=cue[2])]
