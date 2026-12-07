"""Offer safe outlets, progressive passes and a carrying lane given opponent reach time."""
from math import cos,hypot,pi,sin
from tactical_context import KEYS,direction,xy
from player_context import ACTION_KEYS,ACTIONS
from set_piece_context import report as base_report


def report(state, config):
    base=base_report(state,config)
    n=state["active"]
    if state["mode"]!="normal" or state["possession"]!=[0,n] or n==0:
        return base
    params=config["possession_shape"]
    ahead=state["score"][0]>state["score"][1]
    if params.get("only_ahead") and not ahead:return base
    me=xy(state["ours"][n])
    if params.get("own_half") and me[0]>.05:return base
    them=[(xy(p),xy(v)) for p,v,on in zip(state["theirs"],state["theirs_direction"],state["theirs_active"]) if on]
    if not them:return base
    held=next((key for key,a in zip(ACTION_KEYS[1:9],ACTIONS[1:9]) if a in state["sticky"]),None)
    press=min(hypot(p[0]-me[0],p[1]-me[1]) for p,v in them)
    line=sorted((p[0] for p,v in them),reverse=True)
    onside=max(0,state["ball"][0],line[1] if len(line)>1 else 1)
    candidates=[]
    for i,p in enumerate(state["ours"]):
        if i in (n,0) or not state["ours_active"][i]:continue
        x,y=xy(p);dx,dy=x-me[0],y-me[1];dist=hypot(dx,dy)
        if x>onside+.002 or x<-.82 or not .10<dist<.57 or dx<-.3:continue
        key=direction((x,y),me)
        margin=30
        pace=.055 if dist>.29 else .04
        for ratio in (.25,.5,.75,1.):
            crossing_time=2+dist*ratio/pace
            px,py=me[0]+dx*ratio,me[1]+dy*ratio
            for (ox,oy),(vx,vy) in them:
                # Extrapolate only the next two ticks of each opponent's momentum.
                flight=hypot(ox+2*vx-px,oy+2*vy-py)/.013-crossing_time
                margin=min(margin,flight)
        if margin<.7:continue
        quality=min(12,margin)+dx*(8 if ahead else 17)-2*dist+(2.0 if key==held else 0)
        candidates.append((quality,margin,dx,dist,key))
    advances=[]
    for i,key in enumerate(KEYS):
        dx,dy=cos(i*pi/4),sin(i*pi/4)
        end=me[0]+.105*dx,me[1]+.105*dy
        if abs(end[0])>.985 or abs(end[1])>.615:continue
        room=min(hypot(end[0]-(p[0]+v[0]*3),end[1]-(p[1]+v[1]*3)) for p,v in them)
        progress=hypot(1-me[0],me[1])-hypot(1-end[0],end[1])
        advances.append((min(.19,room)+progress*(.6 if ahead else 1.2)+(.016 if held==key else 0),key))
    if not advances:return base
    run=max(advances)[1]
    choices=[]
    shotme=me[0]>.72 and abs(me[1])<.23
    if shotme:choices.append(("s","shoot at goal"))
    if candidates:
        _,margin,dx,dist,key=max(candidates)
        why="forward receiver" if dx>.06 else "supporting receiver"
        if held==key:
            choices.append(("p" if dist<.30 else "l","pass now to open "+why))
        else:choices.append((key,"face open "+why))
    choices.append((run,"carry through open lane"))
    desc="On ball, "+("shooting range" if shotme else "outside shooting range")+", "+("pressed" if press<.10 else "in space")
    if ahead:desc+=", protecting lead"
    grouped={}
    for k,v in choices:grouped.setdefault(k,[]).append(v)
    return desc+". "+" | ".join(f"{k}={' and '.join(v)}" for k,v in grouped.items())
