"""Estimate reach, pressure and an open first-touch direction from a live loose ball."""
from math import dist,hypot
from short_pass_projection import UNIT,projected
from shot_preparation import metres
from phase_controls import keys_for
from sampling_protocol import MENU_SUFFIX

SYSTEM=("You control @ in our half, attacking right. The ball is still loose. Read who can reach it, "
        "which side the opponent is closing from and where a first touch would take you. "
        "Choose one shown button."+MENU_SUFFIX)
HEADINGS=dict(zip("63214789",("right","down-right","down","down-left","left","up-left","up","up-right")))


def approach(rows,i):
    s=rows[i]["state"];n=s["active"]
    if (n<=0 or s["mode"]!="normal" or s["possession"][0]!=-1 or "sprint" not in s["sticky"]
            or s["ball"][0]>-.18 or s["ball"][2]>1.1):
        return
    me=metres(s["ours"][n]);b=metres(s["ball"]);v=metres(s["ours_direction"][n]);bv=metres(s["ball_direction"])
    gap=dist(me,b);speed=hypot(*v)
    if not 2<=gap<=8 or speed<.18:return
    # A short look-ahead in current velocities finds the expected meeting point.
    def ball(t):return b[0]+t*bv[0],b[1]+t*bv[1]
    t=min(range(1,7),key=lambda t:dist(projected(s,"ours",n,t),ball(t)))
    point=ball(t);arrival=projected(s,"ours",n,t);miss=dist(point,arrival)
    if miss>1.85 or t<2 or gap-miss<1.1:return
    others=[(projected(s,"theirs",j,t),j) for j,on in enumerate(s["theirs_active"]) if on]
    rival,j=min(others,key=lambda q:dist(point,q[0]));pressure=dist(point,rival)
    if pressure>6:return
    # Compare attainable headings at contact, then the space for the next touch.
    candidates=[]
    for k,(u,w) in UNIT.items():
        inertia=min(t,2)*.8
        dest=(me[0]+inertia*v[0]+(t-inertia)*.56*u,me[1]+inertia*v[1]+(t-inertia)*.56*w)
        reach=dist(point,dest)
        if reach>2 or dest[0]<-53.5 or abs(dest[1])>34:continue
        exit_point=(point[0]+2*u,point[1]+2*w)
        room=min(dist(exit_point,p) for p,_ in others)
        danger=(max(0,-u) if point[0]<-33 and abs(point[1])<15 else 0)
        candidates.append((min(8,room)-1.6*reach-2*danger+.20*u+.16*w*(1 if point[1]>0 else -1),k,reach,room))
    if not candidates:return
    _,aim,reach,room=max(candidates)
    return dict(aim=aim,eta=t,miss=round(miss,2),pressure=round(pressure,2),
                room=round(room,2),reach=round(reach,2),shirt=n,rival=j,
                x=round(me[0],1),y=round(me[1],1),speed=round(speed,2),ball_speed=round(hypot(*bv),2))


def menu(rows,start,i,base,event):
    aim=event["aim"];s=rows[i]["state"]
    if base==aim:return
    if i>start:
        if i-start>=min(3,event["eta"]) or rows[start]["reply"]!=aim or event["key"]==aim:return
        for r in rows[start:i]:
            if r["reply"]!=aim:return
        if s["active"]!=event["shirt"] or s["possession"][0]!=-1 or s["mode"]!="normal" or s["score"]!=rows[start]["state"]["score"]:return
        detail="The ball is still loose as you approach."
    else:
        detail=(f"@ #{event['shirt']} is approaching a loose ball in our half. Opponent #{event['rival']} "
                f"projects within {event['pressure']:.0f} m of the meeting point in {event['eta']/10:.1f} s. "
                f"A first touch {HEADINGS[aim]} projects {event['room']:.0f} m from the nearest opponent.")
    label=keys_for(True,True,True)[base].replace("_"," ")
    return f"{detail} {aim}=move {HEADINGS[aim]} to meet the ball | {base}={label}"
