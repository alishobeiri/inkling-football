"""Estimate who can receive a newly released opponent pass using only the ball in flight."""
from math import dist,hypot

from lead_reception import ahead, dot, unit
from shot_preparation import metres
from tactical_context import direction


def cover(state, shirt):
    point=metres(state["theirs"][shirt])
    dx,dy=-54.4-point[0],-point[1]
    length=max(.01,hypot(dx,dy))
    ours=[(j,metres(pos)) for j,(pos,on) in enumerate(zip(state["ours"],state["ours_active"])) if j and on]
    lane=[]
    for _,(x,y) in ours:
        forward=((x-point[0])*dx+(y-point[1])*dy)/length
        if 0<forward<length:lane.append(abs((x-point[0])*dy-(y-point[1])*dx)/length)
    close,nearest=min((dist(p,point),j) for j,p in ours)
    return dict(gap=round(close,2),nearest=nearest,screen=min(lane,default=99)<2.5,
                active_gap=round(dist(metres(state["ours"][state["active"]]),point),2))


def candidates(previous, state):
    if (state["mode"]!="normal" or previous["mode"]!="normal" or state["score"][1] or
            state["possession"][0]!=-1 or previous["possession"][0]!=1 or state["ball"][0]>.15):
        return []
    ball=metres(state["ball"]);flight=metres(state["ball_direction"])
    speed=hypot(*flight)
    if speed<.30 or state["ball"][2]>3:return []
    passer=previous["possession"][1]
    ball_axis=unit(*flight)
    ours=[metres(p) for p,on in zip(state["ours"],state["ours_active"]) if on]
    path=[(t,ahead(ball,flight,t*(1-.013*t))) for t in (2,4,6,8,10,12,14)]
    results=[]
    for n,(position,on) in enumerate(zip(state["theirs"],state["theirs_active"])):
        if not n or not on or n==passer:continue
        me=metres(position);v=metres(state["theirs_direction"][n])
        ray=(me[0]-ball[0],me[1]-ball[1]);forward=dot(ray,ball_axis)
        if forward<-.4 or forward>speed*15+7:continue
        # Extend current strides briefly. Players can turn during a longer pass.
        separation=[dist(ahead(me,v,min(t,4)),p) for t,p in path]
        j=min(range(len(path)),key=lambda j:separation[j]-.22*path[j][0])
        t,arrival=path[j];seam=separation[j]
        if seam>8 or arrival[0]>-13:continue
        near=min(dist(me,p) for p in ours)
        corridor=min(dist(arrival,p) for p in ours)
        across=abs(ray[0]*ball_axis[1]-ray[1]*ball_axis[0])
        x=[forward,across,dist(me,ball),speed,state["ball"][2],state["ball_direction"][2],
           *separation,seam,t,near,corridor,corridor-seam,me[0],abs(me[1]),arrival[0],
           abs(arrival[1]),dot(v,ball_axis),hypot(*v)]
        results.append(dict(shirt=n,x=x,t=t,gap=seam,meet=arrival,now=dist(me,ball)))
    return results


def defensive_offer(rows,i,key,model):
    from crowded_regain import MOVEMENT,probability
    if not i or key not in MOVEMENT:return None
    s=rows[i]["state"]
    if s["active"]<=0:return None
    opts=candidates(rows[i-1]["state"],s)
    if not opts:return None
    p,receiver=max(((probability(o["x"],model["weights"]),o) for o in opts),key=lambda v:v[0])
    meet=receiver["meet"];n=receiver["shirt"]
    if p<model["cut"] or meet[0]>-20.672 or abs(meet[1])>16 or cover(s,n)["screen"]:return None
    pos=metres(s["ours"][s["active"]]);goal=unit(-54.4-meet[0],-meet[1])
    near=ahead(meet,goal,2.5);gap=dist(pos,near)
    better,shirt=min((dist(metres(pt),near),j) for j,(pt,on) in enumerate(zip(s["ours"],s["ours_active"])) if j and on)
    if gap>6 and better+2.5<gap:
        alt="w";kind="switch"
        alt_text=f"w=request a defender switch. Our #{shirt} is closest to the lane. The game picks who takes control"
    elif gap<=8:
        alt=direction(near,pos);kind="screen"
        alt_text=f"{alt}={MOVEMENT[alt]}, move @ across the receiver's shooting lane"
    else:return None
    if key==alt:return None
    labels=[f"{key}={MOVEMENT[key]}, your planned button",alt_text]
    if (s["steps_left"]+s["active"])%2:labels.reverse()
    score="-".join(map(str,s["score"]))
    text=(f"Score {score}. Ball in flight from their #{rows[i-1]['state']['possession'][1]}. "
          f"Their #{n} may receive in the middle in {receiver['t']/10:.1f} s, {54.4+meet[0]:.0f} m from our goal line. "
          f"No outfielder screens his goal lane now. You control @ #{s['active']}, {gap:.1f} m from a blocking point. "
          f"Our #{shirt} is {better:.1f} m from that point. "+" | ".join(labels))
    return text,dict(original=key,alternative=alt,kind=kind,receiver=n,nearest=shirt,options=[key,alt])
